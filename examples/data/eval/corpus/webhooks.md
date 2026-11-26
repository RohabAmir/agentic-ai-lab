# Webhooks
Webhooks send a signed POST request to your endpoint when projects, tasks or comments change.
Verify the X-Nimbus-Signature header using HMAC-SHA256 with your webhook secret.
Failed deliveries are retried with exponential backoff for up to 24 hours, then the webhook is paused.
