#pragma once

#include <QObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QNetworkAccessManager>
#include <QJsonObject>
#include <QJsonArray>

class OpenAIClient : public QObject
{
  Q_OBJECT

public:
  explicit OpenAIClient(QObject *parent = nullptr);

  bool hasApiKey() const;
  QString missingKeyMessage() const;
  QNetworkReply *createResponse(const QJsonObject& body);
  QNetworkReply *submitToolOutputs(const QString& responseId, const QJsonArray& toolOutputs);
  QString describeError(QNetworkReply *reply) const;

private:
  QNetworkRequest makeRequest(const QString& path) const;

  QNetworkAccessManager networkAccessManager;
  QString apiKey;
};
