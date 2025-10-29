#include "agent/OpenAIClient.h"

#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QUrl>

#include "platform/PlatformUtils.h"

namespace {
constexpr auto kApiBase = "https://api.openai.com";
constexpr auto kResponsesPath = "/v1/responses";
}

OpenAIClient::OpenAIClient(QObject *parent)
  : QObject(parent),
    apiKey(QString::fromUtf8(qgetenv("OPENAI_API_KEY")).trimmed())
{
}

bool OpenAIClient::hasApiKey() const { return !apiKey.isEmpty(); }

QString OpenAIClient::missingKeyMessage() const
{
  return tr("Set the OPENAI_API_KEY environment variable to enable Vibe chat.");
}

QNetworkReply *OpenAIClient::createResponse(const QJsonObject& body)
{
  if (!hasApiKey()) return nullptr;

  QJsonDocument payload(body);
  auto data = payload.toJson(QJsonDocument::Compact);
  return networkAccessManager.post(makeRequest(QString::fromUtf8(kResponsesPath)), data);
}

QNetworkReply *OpenAIClient::submitToolOutputs(const QString& responseId, const QJsonArray& toolOutputs)
{
  if (!hasApiKey()) return nullptr;

  QJsonObject payload{{QStringLiteral("tool_outputs"), toolOutputs}};
  QJsonDocument doc(payload);
  const QString path =
    QStringLiteral("/v1/responses/%1/submit_tool_outputs").arg(responseId);
  return networkAccessManager.post(makeRequest(path), doc.toJson(QJsonDocument::Compact));
}

QString OpenAIClient::describeError(QNetworkReply *reply) const
{
  if (!reply) return tr("OpenAI request failed: unknown error.");

  if (reply->error() == QNetworkReply::OperationCanceledError) {
    return tr("OpenAI request cancelled.");
  }

  const auto statusCode = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
  const auto raw = reply->readAll();

  QString message;
  if (!raw.isEmpty()) {
    QJsonParseError parseError;
    const auto doc = QJsonDocument::fromJson(raw, &parseError);
    if (parseError.error == QJsonParseError::NoError && doc.isObject()) {
      const auto errorValue = doc.object().value(QStringLiteral("error"));
      if (errorValue.isObject()) {
        message = errorValue.toObject().value(QStringLiteral("message")).toString();
      }
    }
    if (message.isEmpty()) {
      message = QString::fromUtf8(raw.trimmed());
    }
  }

  if (message.isEmpty()) {
    message = reply->errorString();
  }

  if (statusCode > 0) {
    return tr("OpenAI request failed (%1): %2").arg(statusCode).arg(message);
  }

  return tr("OpenAI request failed: %1").arg(message);
}

QNetworkRequest OpenAIClient::makeRequest(const QString& path) const
{
  QUrl url(QString::fromUtf8(kApiBase) + path);
  QNetworkRequest request(url);
  request.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
  request.setRawHeader("Authorization", QByteArray("Bearer ").append(apiKey.toUtf8()));
  request.setRawHeader("Accept", QByteArrayLiteral("application/json"));
  request.setHeader(QNetworkRequest::UserAgentHeader,
                    QString::fromStdString(PlatformUtils::user_agent()));
  return request;
}
