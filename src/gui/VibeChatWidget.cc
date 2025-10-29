#include "gui/VibeChatWidget.h"

#include <QScrollBar>
#include <QTextCursor>
#include <QTextDocument>
#include <QTextOption>

#include "gui/qtgettext.h"
#include "ui_VibeChatWidget.h"

namespace {
QString extractBody(const QString& html)
{
  const QString bodyTag = QStringLiteral("<body");
  const int bodyIndex = html.indexOf(bodyTag, 0, Qt::CaseInsensitive);
  if (bodyIndex < 0) return html;

  const int bodyStart = html.indexOf(QLatin1Char('>'), bodyIndex);
  if (bodyStart < 0) return html;

  const int closeIndex = html.indexOf(QStringLiteral("</body>"), bodyStart, Qt::CaseInsensitive);
  if (closeIndex < 0) return html.mid(bodyStart + 1);

  return html.mid(bodyStart + 1, closeIndex - bodyStart - 1);
}
}  // namespace

VibeChatWidget::VibeChatWidget(QWidget *parent)
  : QWidget(parent), ui(std::make_unique<Ui::VibeChatWidget>()), busy(false), inputEnabled(true)
{
  ui->setupUi(this);

  ui->messageView->document()->setDefaultStyleSheet(
    QStringLiteral(".message{margin:0 0 1.2em 0;}"
                   ".message-header{font-weight:600;margin-bottom:0.35em;}"
                   ".message-body img{max-width:100%%;}"));
  ui->messageView->setWordWrapMode(QTextOption::WrapAtWordBoundaryOrAnywhere);

  connect(ui->sendButton, &QPushButton::clicked, this, &VibeChatWidget::handleSend);
  connect(ui->stopButton, &QPushButton::clicked, this, &VibeChatWidget::stopRequested);
  connect(ui->newChatButton, &QPushButton::clicked, this, &VibeChatWidget::newChatRequested);
  connect(ui->promptInput->document(), &QTextDocument::contentsChanged, this,
          &VibeChatWidget::handlePromptChanged);

  updateSendButtonState();
}

VibeChatWidget::~VibeChatWidget() = default;

void VibeChatWidget::appendUserMessage(const QString& markdown)
{
  appendMessage(MessageType::User, markdown);
}

void VibeChatWidget::appendAssistantMessage(const QString& markdown)
{
  appendMessage(MessageType::Assistant, markdown);
}

void VibeChatWidget::appendToolMessage(const QString& markdown)
{
  appendMessage(MessageType::Tool, markdown);
}

void VibeChatWidget::appendSystemMessage(const QString& markdown)
{
  appendMessage(MessageType::System, markdown);
}

void VibeChatWidget::appendErrorMessage(const QString& markdown)
{
  appendMessage(MessageType::Error, markdown);
}

void VibeChatWidget::clearConversation()
{
  ui->messageView->clear();
  clearPrompt();
}

void VibeChatWidget::clearPrompt()
{
  ui->promptInput->clear();
  updateSendButtonState();
}

void VibeChatWidget::focusPrompt()
{
  ui->promptInput->setFocus(Qt::TabFocusReason);
  auto cursor = ui->promptInput->textCursor();
  cursor.movePosition(QTextCursor::End);
  ui->promptInput->setTextCursor(cursor);
}

void VibeChatWidget::setBusy(bool nextBusy)
{
  if (busy == nextBusy) return;
  busy = nextBusy;
  ui->stopButton->setEnabled(busy);
  updateSendButtonState();
}

void VibeChatWidget::setInputEnabled(bool enabled)
{
  if (inputEnabled == enabled) {
    updateSendButtonState();
    return;
  }

  inputEnabled = enabled;
  ui->promptInput->setEnabled(enabled);
  updateSendButtonState();
}

void VibeChatWidget::showStatusMessage(const QString& text)
{
  ui->statusLabel->setText(text);
  ui->statusLabel->setVisible(!text.isEmpty());
}

void VibeChatWidget::clearStatusMessage()
{
  showStatusMessage(QString());
}

void VibeChatWidget::handleSend()
{
  const auto prompt = ui->promptInput->toPlainText().trimmed();
  if (prompt.isEmpty()) return;

  emit sendPrompt(prompt);
  clearPrompt();
}

void VibeChatWidget::handlePromptChanged()
{
  updateSendButtonState();
}

void VibeChatWidget::appendMessage(MessageType type, const QString& markdown)
{
  const QString label = roleLabel(type);
  QString content = markdownToHtml(markdown);
  const QString block = QStringLiteral(
    "<div class=\"message %1\"><div class=\"message-header\">%2</div><div class=\"message-body\">%3</div></div>")
                          .arg(cssClass(type), label.toHtmlEscaped(), content);

  auto cursor = ui->messageView->textCursor();
  cursor.movePosition(QTextCursor::End);
  cursor.insertHtml(block);
  cursor.insertBlock();
  ui->messageView->setTextCursor(cursor);
  ui->messageView->verticalScrollBar()->setValue(ui->messageView->verticalScrollBar()->maximum());
}

QString VibeChatWidget::markdownToHtml(const QString& markdown) const
{
#if QT_VERSION >= QT_VERSION_CHECK(5, 14, 0)
  QTextDocument doc;
  doc.setMarkdown(markdown);
  return extractBody(doc.toHtml("UTF-8"));
#else
  QString html = markdown.toHtmlEscaped();
  html.replace(QStringLiteral("\n"), QStringLiteral("<br/>"));
  return html;
#endif
}

QString VibeChatWidget::roleLabel(MessageType type) const
{
  switch (type) {
  case MessageType::User: return tr("You");
  case MessageType::Assistant: return tr("Vibe");
  case MessageType::Tool: return tr("Tool");
  case MessageType::System: return tr("System");
  case MessageType::Error: return tr("Error");
  }
  return QString();
}

QString VibeChatWidget::cssClass(MessageType type) const
{
  switch (type) {
  case MessageType::User: return QStringLiteral("message-user");
  case MessageType::Assistant: return QStringLiteral("message-assistant");
  case MessageType::Tool: return QStringLiteral("message-tool");
  case MessageType::System: return QStringLiteral("message-system");
  case MessageType::Error: return QStringLiteral("message-error");
  }
  return QString();
}

void VibeChatWidget::updateSendButtonState()
{
  const bool hasText = !ui->promptInput->toPlainText().trimmed().isEmpty();
  ui->sendButton->setEnabled(inputEnabled && !busy && hasText);
}
