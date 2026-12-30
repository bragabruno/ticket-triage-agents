# API

## Create an API key
Workspace admins can create API keys in Settings, Developers, API keys. A key is shown once. Store it in a secret manager.

## Rate limits and 429 errors
The API allows 100 requests per minute per key. Above that it returns HTTP 429 with a Retry-After header. Wait for the number of seconds in the header, then retry with exponential backoff.
