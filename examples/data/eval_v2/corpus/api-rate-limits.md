# API rate limits
The Free plan allows 100 requests per minute per token and Pro allows 1,000.
Requests above the limit receive HTTP 429 Too Many Requests with a Retry-After header in seconds.
Use exponential backoff and spread batch jobs over time to stay below the limit.
