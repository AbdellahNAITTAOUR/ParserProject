# Project Guidelines

## Architecture

- Keep API routes, request and response models, configuration, and business services separate.
- Route handlers coordinate HTTP concerns only. Services contain document-processing behavior.
- Use FastAPI dependency injection for configurable or stateful services.
- Read configuration from environment variables through `app.core.config.Settings`; never hardcode credentials or environment-specific values.
- Preserve document structure and metadata through parsing, processing, chunking, embedding, and storage.
- Keep the ingestion pipeline synchronous for the prototype. Document any future background-processing design before implementing it.

## Coding Conventions

- Target Python 3.11 and use type hints for public functions and methods.
- Use Pydantic models to validate API inputs and outputs.
- Use clear, domain-specific names and small focused modules.
- Raise meaningful domain or HTTP exceptions; log failures with relevant context without exposing sensitive data.
- Write code, comments, log messages, and documentation in English.
- Pin dependencies and verify installed library APIs before relying on them.
- Prefer the smallest correct implementation. Do not add abstractions without a concrete use.

## Testing Requirements

- Add or update automated tests for every behavior change.
- Run the relevant test suite before reporting a phase complete.
- Unit test processing, chunking, embedding interfaces, and metadata handling with mocks where appropriate.
- Add endpoint tests for FastAPI routes.
- Add integration tests for Qdrant and the ingestion pipeline when those phases are implemented.
- Execute and document at least one real end-to-end test with Docling, Sentence Transformers, and Qdrant before declaring the prototype complete.
