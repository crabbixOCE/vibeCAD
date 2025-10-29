#pragma once

#include <memory>
#include <QWidget>

namespace Ui {
class VibeChatWidget;
}

class VibeChatWidget : public QWidget
{
  Q_OBJECT

public:
  explicit VibeChatWidget(QWidget *parent = nullptr);
  ~VibeChatWidget() override;

  void appendUserMessage(const QString& markdown);
  void appendAssistantMessage(const QString& markdown);
  void appendToolMessage(const QString& markdown);
  void appendSystemMessage(const QString& markdown);
  void appendErrorMessage(const QString& markdown);
  void clearConversation();
  void clearPrompt();
  void focusPrompt();
  void setBusy(bool busy);
  void setInputEnabled(bool enabled);
  void showStatusMessage(const QString& text);
  void clearStatusMessage();
  bool isBusy() const { return busy; }

signals:
  void sendPrompt(const QString& prompt);
  void stopRequested();
  void newChatRequested();

private slots:
  void handleSend();
  void handlePromptChanged();

private:
  enum class MessageType { User, Assistant, Tool, System, Error };

  void appendMessage(MessageType type, const QString& markdown);
  QString markdownToHtml(const QString& markdown) const;
  QString roleLabel(MessageType type) const;
  QString cssClass(MessageType type) const;
  void updateSendButtonState();

  std::unique_ptr<Ui::VibeChatWidget> ui;
  bool busy;
  bool inputEnabled;
};
