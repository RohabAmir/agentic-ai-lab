# API limits

The free plan allows 100 requests per minute and the Pro plan allows 1,000 requests per minute.
Requests over the limit receive HTTP 429 with a Retry-After header.
Webhooks retry failed deliveries with exponential backoff for up to 24 hours.
