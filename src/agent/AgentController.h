#pragma once

#include <memory>

#include <QJsonArray>
#include <QJsonObject>
#include <QObject>
#include <QPointer>
#include <QVector>

class MainWindow;
class QNetworkReply;
class VibeChatWidget;
class OpenAIClient;
struct Message;

class AgentController : public QObject
{
  Q_OBJECT

public:
  AgentController(MainWindow *mainWindow, QObject *parent = nullptr);
  ~AgentController() override;

  void recordLogMessage(const Message& message);
  void setChatWidget(VibeChatWidget *widget);

public slots:
  void run(const QString& userPrompt);
  void stop();
  void startNewChat();

signals:
  void busyChanged(bool busy);

private slots:
  void handleResponseFinished();

private:
  struct LogEntry {
    QString group;
    QString message;
  };

  void resetConversation();
  void setBusy(bool busy);
  void sendConversationToModel();
  void setActiveReply(QNetworkReply *reply);
  bool processRequiredAction(const QJsonObject& responseObject);
  bool processFunctionCalls(const QJsonObject& responseObject);
  bool handleToolCalls(const QJsonArray& calls, QJsonArray& outputs);
  QJsonObject runTool(const QString& name, const QJsonObject& arguments, QString& errorMessage);
  QJsonObject toolReadScad(QString& error);
  QJsonObject toolWriteScad(const QJsonObject& args, QString& error);
  QJsonObject toolApplyScadEdits(const QJsonObject& args, QString& error);
  QJsonObject toolPreview(QString& error);
  QJsonObject toolGetLogs(const QJsonObject& args, QString& error);
  QJsonObject toolCaptureScreenshots(const QJsonObject& args, QString& error);
  QVector<QString> normalizeAngles(const QJsonArray& array, QString& error) const;
  void appendAssistantMessage(const QString& markdown);
  void failWithError(const QString& message);
  void finishCurrentRun();
  void resetStopState();
  void cancelActiveReply();
  QJsonArray toolDefinitions() const;
  QJsonObject buildRequestPayload() const;
  QJsonObject makeMessage(const QString& role, const QString& content) const;
  QJsonObject makeToolMessage(const QString& toolCallId, const QString& content) const;
  QString systemPrompt() const;

  MainWindow *mainWindow;
  QPointer<VibeChatWidget> chatWidget;
  std::unique_ptr<OpenAIClient> client;
  QJsonArray conversation;
  QPointer<QNetworkReply> activeReply;
  QVector<LogEntry> logBuffer;
  bool running;
  bool userStopRequested;
  QString activeResponseId;
  bool lastStatusWasError;

  static constexpr int kMaxLogEntries = 500;
};
