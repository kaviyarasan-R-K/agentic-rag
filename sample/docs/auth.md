# Authentication

## API tokens
Quillstream connectors that talk to hosted services authenticate with API tokens. Create a token in the dashboard and store it in the QUILL_API_TOKEN environment variable. Never commit tokens to version control.

## Logging in from the command line
Run `quill login` to store a token for interactive use. The token is saved in your home directory with permissions that only your user can read. Run `quill logout` to remove it.

## Scopes
Each token has one or more scopes. The read scope allows reading pipeline state, write allows deploying and running pipelines, and admin allows managing tokens and members. Use the narrowest scope that works.

## Rotating tokens
Tokens expire after 90 days. Rotate a token by creating a new one, updating the environment variable, and then revoking the old token. Quillstream accepts both tokens during the overlap so no downtime is needed.

## Error codes
An HTTP 401 response means the token is missing, invalid or expired. An HTTP 403 response means the token is valid but its scope is too narrow for the action.
