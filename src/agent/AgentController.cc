#include "agent/AgentController.h"

#include <algorithm>
#include <array>

#include <QBuffer>
#include <QByteArray>
#include <QCoreApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QNetworkReply>
#include <QIODevice>
#include <QSet>
#include <QStringList>

#include <Qsci/qsciscintilla.h>

#include "agent/OpenAIClient.h"
#include "gui/MainWindow.h"
#include "gui/ScintillaEditor.h"
#include "gui/TabManager.h"
#include "gui/VibeChatWidget.h"
#include "gui/QGLView.h"
#include "utils/printutils.h"

namespace {
constexpr int kDefaultLogTail = 40;
constexpr auto kModelName = "gpt-5";

QString contentFromTextPayload(const QJsonValue& value)
{
  if (value.isString()) return value.toString();
  if (!value.isObject()) return QString();
  const auto object = value.toObject();
  if (object.contains(QStringLiteral("value"))) {
    return object.value(QStringLiteral("value")).toString();
  }
  return object.value(QStringLiteral("text")).toString();
}

struct ParsedToolCall {
  QString id;
  QString name;
  QJsonValue arguments;
};

bool decodeToolCallObject(const QJsonObject& object, ParsedToolCall& out)
{
  QString id = object.value(QStringLiteral("id")).toString();
  if (id.isEmpty()) {
    id = object.value(QStringLiteral("call_id")).toString();
  }
  if (id.isEmpty()) {
    id = object.value(QStringLiteral("tool_call_id")).toString();
  }

  QString name = object.value(QStringLiteral("name")).toString();
  QJsonValue arguments = object.value(QStringLiteral("arguments"));

  if (name.isEmpty()) {
    // Try nested function shape
    const auto functionObject = object.value(QStringLiteral("function")).toObject();
    if (!functionObject.isEmpty()) {
      if (id.isEmpty()) {
        id = functionObject.value(QStringLiteral("id")).toString();
      }
      name = functionObject.value(QStringLiteral("name")).toString();
      arguments = functionObject.value(QStringLiteral("arguments"));
    }
  }

  if (name.isEmpty()) return false;

  if (arguments.isUndefined()) {
    arguments = QJsonValue();
  }

  if (id.isEmpty()) return false;

  out = ParsedToolCall{id, name, arguments};
  return true;
}

bool decodeToolCallContainer(const QJsonObject& object, ParsedToolCall& out)
{
  if (decodeToolCallObject(object, out)) return true;
  const auto nested = object.value(QStringLiteral("tool_call"));
  if (nested.isObject() && decodeToolCallObject(nested.toObject(), out)) return true;
  return false;
}
}  // namespace

AgentController::AgentController(MainWindow *mainWindow, QObject *parent)
  : QObject(parent),
    mainWindow(mainWindow),
    client(std::make_unique<OpenAIClient>(this)),
    running(false),
    userStopRequested(false),
    lastStatusWasError(false)
{
  resetConversation();
}

AgentController::~AgentController() = default;

void AgentController::setChatWidget(VibeChatWidget *widget)
{
  if (chatWidget == widget) return;

  if (chatWidget) {
    disconnect(chatWidget, nullptr, this, nullptr);
  }

  chatWidget = widget;
  if (!chatWidget) return;

  chatWidget->setBusy(running);
  chatWidget->setInputEnabled(client->hasApiKey());
  if (!client->hasApiKey()) {
    chatWidget->showStatusMessage(client->missingKeyMessage());
    lastStatusWasError = true;
  } else {
    chatWidget->clearStatusMessage();
    lastStatusWasError = false;
  }

  connect(chatWidget, &VibeChatWidget::sendPrompt, this, &AgentController::run);
  connect(chatWidget, &VibeChatWidget::stopRequested, this, &AgentController::stop);
  connect(chatWidget, &VibeChatWidget::newChatRequested, this, &AgentController::startNewChat);
}

void AgentController::recordLogMessage(const Message& message)
{
  QString group;
  if (message.group != message_group::NONE) {
    group = QString::fromStdString(getGroupName(message.group));
  }
  QString text = QString::fromStdString(message.str());
  if (text.isEmpty() && !message.msg.empty()) {
    text = QString::fromStdString(message.msg);
  }
  logBuffer.append({group, text});
  if (logBuffer.size() > kMaxLogEntries) {
    logBuffer.erase(logBuffer.begin(),
                    logBuffer.begin() + (logBuffer.size() - kMaxLogEntries));
  }
}

void AgentController::resetConversation()
{
  conversation = QJsonArray{makeMessage(QStringLiteral("system"), systemPrompt())};
}

void AgentController::run(const QString& userPrompt)
{
  if (!chatWidget) return;

  const auto trimmed = userPrompt.trimmed();
  if (trimmed.isEmpty()) return;

  if (!client->hasApiKey()) {
    chatWidget->appendErrorMessage(client->missingKeyMessage());
    chatWidget->showStatusMessage(client->missingKeyMessage());
    chatWidget->setInputEnabled(false);
    return;
  }

  if (running) {
    chatWidget->appendSystemMessage(tr("Vibe is already working. Stop the current run or wait for it to finish."));
    return;
  }

  chatWidget->clearStatusMessage();
  chatWidget->appendUserMessage(trimmed);
  conversation.append(makeMessage(QStringLiteral("user"), trimmed));
  sendConversationToModel();
}

void AgentController::stop()
{
  if (!running) return;

  userStopRequested = true;
  if (activeReply) {
    cancelActiveReply();
  } else {
    finishCurrentRun();
  }
  if (chatWidget) {
    chatWidget->appendSystemMessage(tr("Stopped current request."));
  }
}

void AgentController::startNewChat()
{
  if (running) stop();

  resetConversation();
  lastStatusWasError = false;
  if (chatWidget) {
    chatWidget->clearConversation();
    chatWidget->setBusy(false);
    if (client->hasApiKey()) {
      chatWidget->setInputEnabled(true);
      chatWidget->clearStatusMessage();
    } else {
      chatWidget->setInputEnabled(false);
      chatWidget->showStatusMessage(client->missingKeyMessage());
    }
  }
}

void AgentController::handleResponseFinished()
{
  auto *reply = qobject_cast<QNetworkReply *>(sender());
  if (!reply) return;

  if (reply == activeReply) {
    activeReply = nullptr;
  }

  if (reply->error() != QNetworkReply::NoError) {
    if (reply->error() == QNetworkReply::OperationCanceledError && userStopRequested) {
      // already notified user via stop()
    } else {
      failWithError(client->describeError(reply));
    }
    finishCurrentRun();
    reply->deleteLater();
    return;
  }

  const QByteArray payload = reply->readAll();
  QJsonParseError parseError{};
  const auto document = QJsonDocument::fromJson(payload, &parseError);
  if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
    failWithError(tr("OpenAI returned an invalid payload."));
    finishCurrentRun();
    reply->deleteLater();
    return;
  }

  const auto responseObject = document.object();

  // Handle tool calls (Responses API tool loop)
  if (processFunctionCalls(responseObject)) {
    reply->deleteLater();
    return;
  }

  QStringList messageParts;
  const auto outputArray = responseObject.value(QStringLiteral("output")).toArray();
  for (const auto& itemValue : outputArray) {
    const auto item = itemValue.toObject();
    if (item.value(QStringLiteral("type")).toString() != QStringLiteral("message")) continue;

    const auto contentArray = item.value(QStringLiteral("content")).toArray();
    for (const auto& contentValue : contentArray) {
      const auto contentObj = contentValue.toObject();
      const auto type = contentObj.value(QStringLiteral("type")).toString();
      if (type == QStringLiteral("text") || type == QStringLiteral("output_text")) {
        const auto text = contentFromTextPayload(contentObj.value(QStringLiteral("text"))).trimmed();
        if (!text.isEmpty()) messageParts.append(text);
      } else if (type == QStringLiteral("image") || type == QStringLiteral("output_image")) {
        const auto imageObj = contentObj.value(QStringLiteral("image")).toObject();
        QString base64 = imageObj.value(QStringLiteral("base64")).toString();
        if (base64.isEmpty()) base64 = imageObj.value(QStringLiteral("b64_json")).toString();
        if (base64.isEmpty()) base64 = contentObj.value(QStringLiteral("image_base64")).toString();
        if (!base64.isEmpty()) {
          const auto alt = imageObj.value(QStringLiteral("alt")).toString(QStringLiteral("Screenshot"));
          messageParts.append(QStringLiteral("![%1](data:image/png;base64,%2)").arg(alt, base64));
        }
      }
    }
  }

  QString assistantMessage = messageParts.join(QStringLiteral("\n\n")).trimmed();
  if (assistantMessage.isEmpty()) {
    assistantMessage = responseObject.value(QStringLiteral("output_text")).toString().trimmed();
  }
  if (assistantMessage.isEmpty()) {
    assistantMessage = QString::fromUtf8(payload);
  }

  appendAssistantMessage(assistantMessage);
  finishCurrentRun();
  reply->deleteLater();
}

void AgentController::setBusy(bool busy)
{
  if (chatWidget) {
    chatWidget->setBusy(busy);
    if (busy && !lastStatusWasError) {
      chatWidget->showStatusMessage(tr("Vibe is thinking..."));
    }
  }
  emit busyChanged(busy);
}

void AgentController::sendConversationToModel()
{
  const auto payload = buildRequestPayload();
  auto *reply = client->createResponse(payload);
  if (!reply) {
    failWithError(client->missingKeyMessage());
    finishCurrentRun();
    return;
  }
  lastStatusWasError = false;
  setActiveReply(reply);
}

// No special tool_outputs field in Responses API; we append developer messages and call create again.

void AgentController::setActiveReply(QNetworkReply *reply)
{
  if (activeReply && activeReply != reply) {
    disconnect(activeReply, nullptr, this, nullptr);
    activeReply->deleteLater();
  }
  activeReply = reply;
  if (activeReply) {
    connect(activeReply, &QNetworkReply::finished, this, &AgentController::handleResponseFinished);
    running = true;
    setBusy(true);
  }
}

bool AgentController::processFunctionCalls(const QJsonObject& responseObject)
{
  const auto outputArray = responseObject.value(QStringLiteral("output")).toArray();
  if (outputArray.isEmpty()) return false;

  QJsonArray calls;
  for (const auto& value : outputArray) {
    const auto item = value.toObject();
    const auto type = item.value(QStringLiteral("type")).toString();
    if (type != QStringLiteral("tool_call") && type != QStringLiteral("function_call")) continue;

    ParsedToolCall parsed{};
    bool decoded = decodeToolCallContainer(item, parsed);
    if (!decoded) {
      const auto nested = item.value(QStringLiteral("tool_call")).toObject();
      if (!nested.isEmpty()) decoded = decodeToolCallContainer(nested, parsed);
    }
    if (!decoded) continue;
    if (parsed.id.isEmpty() || parsed.name.isEmpty()) continue;

    if (chatWidget) chatWidget->appendToolMessage(parsed.name);

    QJsonObject call{
      {QStringLiteral("id"), parsed.id},
      {QStringLiteral("name"), parsed.name}
    };
    if (parsed.arguments.isUndefined()) {
      call.insert(QStringLiteral("arguments"), QJsonValue());
    } else {
      call.insert(QStringLiteral("arguments"), parsed.arguments);
    }
    calls.append(call);
  }

  if (calls.isEmpty()) return false;

  // Do not include tool_call content types in input; only append role:"tool" outputs below.

  // Run tools locally and append tool outputs as role: "tool" messages
  QJsonArray outputs;
  if (!handleToolCalls(calls, outputs)) {
    finishCurrentRun();
    return true;
  }

  if (outputs.isEmpty()) {
    failWithError(tr("No tool outputs were produced."));
    finishCurrentRun();
    return true;
  }

  // Ask model to continue with expanded conversation
  sendConversationToModel();
  if (!activeReply) finishCurrentRun();
  return true;
}

bool AgentController::handleToolCalls(const QJsonArray& calls, QJsonArray& outputs)
{
  for (const auto& value : calls) {
    const auto call = value.toObject();
    const auto callId = call.value(QStringLiteral("id")).toString();
    const auto name = call.value(QStringLiteral("name")).toString();
    if (callId.isEmpty() || name.isEmpty()) {
      failWithError(tr("Invalid tool call received from OpenAI."));
      return false;
    }

    QJsonObject args;
    const auto argumentsValue = call.value(QStringLiteral("arguments"));
    if (argumentsValue.isString()) {
      QJsonParseError parseError{};
      const auto doc = QJsonDocument::fromJson(argumentsValue.toString().toUtf8(), &parseError);
      if (parseError.error == QJsonParseError::NoError && doc.isObject()) {
        args = doc.object();
      }
    } else if (argumentsValue.isObject()) {
      args = argumentsValue.toObject();
    }

    if (chatWidget) {
      chatWidget->showStatusMessage(tr("Running %1...").arg(name));
    }

    QString errorMessage;
    const auto result = runTool(name, args, errorMessage);
    const auto outputString = QString::fromUtf8(QJsonDocument(result).toJson(QJsonDocument::Compact));

    outputs.append(QJsonObject{
      {QStringLiteral("tool_call_id"), callId},
      {QStringLiteral("output"), outputString}
    });

    // Append a developer message containing the tool result as JSON for the model to use.
    QJsonObject wrapper{{QStringLiteral("tool_call_id"), callId},
                        {QStringLiteral("tool_name"), name},
                        {QStringLiteral("output_json"), result}};
    const auto wrapped = QString::fromUtf8(QJsonDocument(wrapper).toJson(QJsonDocument::Compact));
    conversation.append(makeToolMessage(wrapped));

    if (!errorMessage.isEmpty() && chatWidget) {
      chatWidget->appendErrorMessage(errorMessage);
    }
  }

  return true;
}

QJsonObject AgentController::runTool(const QString& name, const QJsonObject& arguments,
                                     QString& errorMessage)
{
  const auto tool = name.toLower();

  if (tool == QStringLiteral("read_scad")) {
    return toolReadScad(errorMessage);
  }
  if (tool == QStringLiteral("write_scad")) {
    return toolWriteScad(arguments, errorMessage);
  }
  if (tool == QStringLiteral("apply_scad_edits")) {
    return toolApplyScadEdits(arguments, errorMessage);
  }
  if (tool == QStringLiteral("preview_object")) {
    return toolPreview(errorMessage);
  }
  if (tool == QStringLiteral("get_logs")) {
    return toolGetLogs(arguments, errorMessage);
  }
  if (tool == QStringLiteral("capture_screenshots")) {
    return toolCaptureScreenshots(arguments, errorMessage);
  }

  errorMessage = tr("Unknown tool: %1").arg(name);
  return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), errorMessage}};
}

QJsonObject AgentController::toolReadScad(QString& error)
{
  if (!mainWindow || !mainWindow->tabManager || !mainWindow->tabManager->editor) {
    error = tr("No active document to read.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  auto *editor = mainWindow->tabManager->editor;
  return QJsonObject{
    {QStringLiteral("ok"), true},
    {QStringLiteral("filepath"), editor->filepath},
    {QStringLiteral("text"), editor->toPlainText()}
  };
}

QJsonObject AgentController::toolWriteScad(const QJsonObject& args, QString& error)
{
  if (!mainWindow || !mainWindow->tabManager || !mainWindow->tabManager->editor) {
    error = tr("No active document to overwrite.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  const auto newTextValue = args.value(QStringLiteral("new_text"));
  if (!newTextValue.isString()) {
    error = tr("write_scad requires a string 'new_text' field.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  auto *editor = dynamic_cast<ScintillaEditor *>(mainWindow->tabManager->editor);
  if (!editor) {
    error = tr("Active editor does not support write_scad.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  editor->setPlainText(newTextValue.toString());
  editor->setContentModified(true);
  editor->contentsRendered = false;
  return QJsonObject{{QStringLiteral("ok"), true}};
}

QJsonObject AgentController::toolApplyScadEdits(const QJsonObject& args, QString& error)
{
  if (!mainWindow || !mainWindow->tabManager || !mainWindow->tabManager->editor) {
    error = tr("No active document for apply_scad_edits.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  const auto editsValue = args.value(QStringLiteral("edits"));
  if (!editsValue.isArray()) {
    error = tr("apply_scad_edits expects an 'edits' array.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  auto *editor = dynamic_cast<ScintillaEditor *>(mainWindow->tabManager->editor);
  if (!editor) {
    error = tr("Active editor does not support apply_scad_edits.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  struct EditSpec {
    int startLine;
    int startCol;
    int endLine;
    int endCol;
    QString replacement;
  };

  QVector<EditSpec> edits;
  for (const auto& value : editsValue.toArray()) {
    const auto obj = value.toObject();
    if (!obj.contains(QStringLiteral("start_line")) || !obj.contains(QStringLiteral("start_col")) ||
        !obj.contains(QStringLiteral("end_line")) || !obj.contains(QStringLiteral("end_col")) ||
        !obj.contains(QStringLiteral("replacement"))) {
      error = tr("Each edit must include start_line, start_col, end_line, end_col, and replacement.");
      return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
    }

    EditSpec spec{
      obj.value(QStringLiteral("start_line")).toInt(),
      obj.value(QStringLiteral("start_col")).toInt(),
      obj.value(QStringLiteral("end_line")).toInt(),
      obj.value(QStringLiteral("end_col")).toInt(),
      obj.value(QStringLiteral("replacement")).toString()
    };
    if (spec.startLine < 0 || spec.startCol < 0 || spec.endLine < 0 || spec.endCol < 0) {
      error = tr("Edit coordinates must be non-negative.");
      return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
    }
    edits.push_back(spec);
  }

  std::sort(edits.begin(), edits.end(), [](const EditSpec& lhs, const EditSpec& rhs) {
    if (lhs.startLine != rhs.startLine) return lhs.startLine > rhs.startLine;
    return lhs.startCol > rhs.startCol;
  });

  auto *qsci = editor->qsci;
  qsci->beginUndoAction();
  for (const auto& edit : edits) {
    qsci->setSelection(edit.startLine, edit.startCol, edit.endLine, edit.endCol);
    qsci->replaceSelectedText(edit.replacement);
  }
  qsci->endUndoAction();

  editor->setContentModified(true);
  editor->contentsRendered = false;

  return QJsonObject{
    {QStringLiteral("ok"), true},
    {QStringLiteral("applied_edits"), edits.size()}
  };
}

QJsonObject AgentController::toolPreview(QString& error)
{
  if (!mainWindow) {
    error = tr("Main window unavailable for preview.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  mainWindow->actionRenderPreview();
  for (int i = 0; i < 3; ++i) {
    mainWindow->processEvents();
    QCoreApplication::processEvents();
  }
  return QJsonObject{{QStringLiteral("ok"), true}};
}

QJsonObject AgentController::toolGetLogs(const QJsonObject& args, QString&)
{
  int tail = kDefaultLogTail;
  const auto tailValue = args.value(QStringLiteral("tail"));
  if (tailValue.isDouble()) {
    tail = std::max(1, tailValue.toInt());
  }

  const int available = logBuffer.size();
  const int startIndex = std::max(0, available - tail);
  QJsonArray lines;
  for (int i = startIndex; i < available; ++i) {
    QJsonObject line{{QStringLiteral("message"), logBuffer[i].message}};
    if (!logBuffer[i].group.isEmpty()) {
      line.insert(QStringLiteral("group"), logBuffer[i].group);
    }
    lines.append(line);
  }

  return QJsonObject{
    {QStringLiteral("ok"), true},
    {QStringLiteral("lines"), lines},
    {QStringLiteral("available"), available}
  };
}

QJsonObject AgentController::toolCaptureScreenshots(const QJsonObject& args, QString& error)
{
  if (!mainWindow || !mainWindow->qglview) {
    error = tr("Viewport unavailable for screenshots.");
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  QVector<QString> angles;
  if (args.contains(QStringLiteral("angles"))) {
    angles = normalizeAngles(args.value(QStringLiteral("angles")).toArray(), error);
    if (!error.isEmpty()) {
      return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
    }
  } else {
    angles = normalizeAngles(QJsonArray(), error);
  }

  auto *view = mainWindow->qglview;
  const auto originalCamera = view->cam;

  QJsonArray images;

  const std::array<std::pair<QString, void (MainWindow::*)()>, 7> angleActions = {{
    {QStringLiteral("front"), &MainWindow::viewAngleFront},
    {QStringLiteral("back"), &MainWindow::viewAngleBack},
    {QStringLiteral("left"), &MainWindow::viewAngleLeft},
    {QStringLiteral("right"), &MainWindow::viewAngleRight},
    {QStringLiteral("top"), &MainWindow::viewAngleTop},
    {QStringLiteral("bottom"), &MainWindow::viewAngleBottom},
    {QStringLiteral("diagonal"), &MainWindow::viewAngleDiagonal},
  }};

  for (const auto& angle : angles) {
    const auto it = std::find_if(angleActions.begin(), angleActions.end(),
                                 [&](const auto& entry) { return entry.first == angle; });
    if (it == angleActions.end()) {
      error = tr("Unsupported angle '%1'.").arg(angle);
      break;
    }

    (mainWindow->*(it->second))();
    mainWindow->processEvents();
    QCoreApplication::processEvents();

    const auto image = view->grabFrame();
    if (image.isNull()) {
      error = tr("Failed to capture screenshot for '%1'.").arg(angle);
      break;
    }

    QByteArray bufferData;
    QBuffer buffer(&bufferData);
    buffer.open(QIODevice::WriteOnly);
    image.save(&buffer, "PNG");
    const auto encoded = QString::fromLatin1(bufferData.toBase64());

    images.append(QJsonObject{
      {QStringLiteral("angle"), angle},
      {QStringLiteral("png_base64"), encoded}
    });
  }

  view->cam = originalCamera;
  view->update();
  mainWindow->processEvents();

  if (!error.isEmpty()) {
    return QJsonObject{{QStringLiteral("ok"), false}, {QStringLiteral("error"), error}};
  }

  return QJsonObject{
    {QStringLiteral("ok"), true},
    {QStringLiteral("images"), images}
  };
}

QVector<QString> AgentController::normalizeAngles(const QJsonArray& array, QString& error) const
{
  const QStringList defaults = {QStringLiteral("front"), QStringLiteral("back"), QStringLiteral("left"),
                                QStringLiteral("right"), QStringLiteral("top"), QStringLiteral("diagonal")};
  const QSet<QString> allowed = {QStringLiteral("front"), QStringLiteral("back"), QStringLiteral("left"),
                                 QStringLiteral("right"), QStringLiteral("top"), QStringLiteral("bottom"),
                                 QStringLiteral("diagonal")};

  if (array.isEmpty()) {
    QVector<QString> result;
    result.reserve(defaults.size());
    for (const auto& angle : defaults) result.append(angle);
    return result;
  }

  QSet<QString> seen;
  QVector<QString> result;
  result.reserve(array.size());
  for (const auto& value : array) {
    if (!value.isString()) {
      error = tr("Each angle must be a string.");
      return {};
    }
    QString angle = value.toString().trimmed().toLower();
    if (!allowed.contains(angle)) {
      error = tr("Unsupported angle '%1'.").arg(angle);
      return {};
    }
    if (seen.contains(angle)) continue;
    seen.insert(angle);
    result.append(angle);
  }

  if (result.isEmpty()) {
    error = tr("No valid angles provided.");
  }
  return result;
}

void AgentController::appendAssistantMessage(const QString& markdown)
{
  if (chatWidget) {
    chatWidget->clearStatusMessage();
    chatWidget->appendAssistantMessage(markdown);
    chatWidget->focusPrompt();
  }
  lastStatusWasError = false;
  conversation.append(makeMessage(QStringLiteral("assistant"), markdown));
}

void AgentController::failWithError(const QString& message)
{
  if (chatWidget) {
    chatWidget->appendErrorMessage(message);
    chatWidget->showStatusMessage(message);
  }
  lastStatusWasError = true;
}

void AgentController::finishCurrentRun()
{
  running = false;
  resetStopState();
  setBusy(false);
}

void AgentController::resetStopState() { userStopRequested = false; }

void AgentController::cancelActiveReply()
{
  if (activeReply) {
    activeReply->abort();
  }
}

QJsonArray AgentController::toolDefinitions() const
{
  const auto emptyParameters = QJsonObject{
    {QStringLiteral("type"), QStringLiteral("object")},
    {QStringLiteral("properties"), QJsonObject{}},
    {QStringLiteral("required"), QJsonArray{}},
    {QStringLiteral("additionalProperties"), false}
  };

  const auto makeFunctionTool = [&](const QString& name, const QString& description,
                                   const QJsonObject& parameters) {
    QJsonObject toolObject{
      {QStringLiteral("type"), QStringLiteral("function")},
      {QStringLiteral("name"), name},
      {QStringLiteral("description"), description},
      {QStringLiteral("parameters"), parameters},
      {QStringLiteral("strict"), true}
    };

    return toolObject;
  };

  QJsonArray tools;
  tools.append(makeFunctionTool(
    QStringLiteral("read_scad"),
    QStringLiteral("Return the current SCAD document text and filepath."),
    emptyParameters));

  tools.append(makeFunctionTool(
    QStringLiteral("write_scad"),
    QStringLiteral("Replace the entire SCAD document with the provided text."),
    QJsonObject{
      {QStringLiteral("type"), QStringLiteral("object")},
      {QStringLiteral("properties"), QJsonObject{
         {QStringLiteral("new_text"), QJsonObject{
            {QStringLiteral("type"), QStringLiteral("string")},
            {QStringLiteral("description"), QStringLiteral("Complete SCAD source to write.")}
         }}
       }},
      {QStringLiteral("required"), QJsonArray{QStringLiteral("new_text")}},
      {QStringLiteral("additionalProperties"), false}
    }));

  tools.append(makeFunctionTool(
    QStringLiteral("apply_scad_edits"),
    QStringLiteral("Apply a list of range replacements to the active SCAD document."),
    QJsonObject{
      {QStringLiteral("type"), QStringLiteral("object")},
      {QStringLiteral("properties"), QJsonObject{
         {QStringLiteral("edits"), QJsonObject{
            {QStringLiteral("type"), QStringLiteral("array")},
            {QStringLiteral("items"), QJsonObject{
               {QStringLiteral("type"), QStringLiteral("object")},
               {QStringLiteral("properties"), QJsonObject{
                  {QStringLiteral("start_line"), QJsonObject{{QStringLiteral("type"), QStringLiteral("integer")}}},
                  {QStringLiteral("start_col"), QJsonObject{{QStringLiteral("type"), QStringLiteral("integer")}}},
                  {QStringLiteral("end_line"), QJsonObject{{QStringLiteral("type"), QStringLiteral("integer")}}},
                  {QStringLiteral("end_col"), QJsonObject{{QStringLiteral("type"), QStringLiteral("integer")}}},
                  {QStringLiteral("replacement"), QJsonObject{{QStringLiteral("type"), QStringLiteral("string")}}}
                }},
               {QStringLiteral("required"),
                QJsonArray{QStringLiteral("start_line"), QStringLiteral("start_col"),
                           QStringLiteral("end_line"), QStringLiteral("end_col"),
                           QStringLiteral("replacement")}},
                {QStringLiteral("additionalProperties"), false}
             }}
         }}
        }},
      {QStringLiteral("required"), QJsonArray{QStringLiteral("edits")}},
      {QStringLiteral("additionalProperties"), false}
    }));

  tools.append(makeFunctionTool(
    QStringLiteral("preview_object"),
    QStringLiteral("Trigger a preview render of the current design."),
    emptyParameters));

  tools.append(makeFunctionTool(
    QStringLiteral("get_logs"),
    QStringLiteral("Fetch recent console and error log lines."),
    QJsonObject{
      {QStringLiteral("type"), QStringLiteral("object")},
      {QStringLiteral("properties"), QJsonObject{
         {QStringLiteral("tail"), QJsonObject{
            {QStringLiteral("type"), QStringLiteral("integer")},
            {QStringLiteral("description"), QStringLiteral("Number of log lines to return.")}
         }}
       }},
      {QStringLiteral("required"), QJsonArray{QStringLiteral("tail")}},
      {QStringLiteral("additionalProperties"), false}
    }));

  tools.append(makeFunctionTool(
    QStringLiteral("capture_screenshots"),
    QStringLiteral("Capture viewport screenshots from one or more camera angles."),
    QJsonObject{
      {QStringLiteral("type"), QStringLiteral("object")},
      {QStringLiteral("properties"), QJsonObject{
         {QStringLiteral("angles"), QJsonObject{
            {QStringLiteral("type"), QStringLiteral("array")},
            {QStringLiteral("items"), QJsonObject{
               {QStringLiteral("type"), QStringLiteral("string")},
               {QStringLiteral("enum"), QJsonArray{QStringLiteral("front"), QStringLiteral("back"),
                                                   QStringLiteral("left"), QStringLiteral("right"),
                                                   QStringLiteral("top"), QStringLiteral("bottom"),
                                                   QStringLiteral("diagonal")}}
             }},
            {QStringLiteral("description"),
             QStringLiteral("Optional list of camera angles to capture.")}
         }}
       }},
      {QStringLiteral("required"), QJsonArray{QStringLiteral("angles")}},
      {QStringLiteral("additionalProperties"), false}
    }));

  return tools;
}

QJsonObject AgentController::buildRequestPayload() const
{
  return QJsonObject{
    {QStringLiteral("model"), QString::fromUtf8(kModelName)},
    {QStringLiteral("input"), conversation},
    {QStringLiteral("tools"), toolDefinitions()},
    {QStringLiteral("metadata"), QJsonObject{
       {QStringLiteral("application"), QStringLiteral("vibeCAD")},
       {QStringLiteral("mode"), QStringLiteral("chat")}
     }}
  };
}

QJsonObject AgentController::makeMessage(const QString& role, const QString& content) const
{
  // Use input_text for user/system; output_text for assistant/tool per Responses API types
  const bool isAssistantLike = (role == QStringLiteral("assistant") || role == QStringLiteral("tool"));
  QJsonObject contentObject{
    {QStringLiteral("type"), isAssistantLike ? QStringLiteral("output_text") : QStringLiteral("input_text")},
    {QStringLiteral("text"), content}
  };
  return QJsonObject{
    {QStringLiteral("role"), role},
    {QStringLiteral("content"), QJsonArray{contentObject}}
  };
}

QJsonObject AgentController::makeToolMessage(const QString& content) const
{
  QJsonObject contentObject{
    {QStringLiteral("type"), QStringLiteral("input_text")},
    {QStringLiteral("text"), content}
  };
  return QJsonObject{
    {QStringLiteral("role"), QStringLiteral("developer")},
    {QStringLiteral("content"), QJsonArray{contentObject}}
  };
}

QString AgentController::systemPrompt() const
{
  return QStringLiteral(
    "You are Vibe, an in-process agent embedded inside vibeCAD (an OpenSCAD fork). "
    "You can inspect and edit the active SCAD document, trigger preview renders, read logs, "
    "and capture viewport screenshots. "
    "Use the provided tools to reason about the current design before replying. "
    "Prefer concise explanations, include relevant code excerpts, and attach screenshots using the "
    "capture_screenshots tool with Markdown image tags that reference the returned data URIs. "
    "Always confirm whether actions succeeded and mention any follow-up steps for the user.");
}
