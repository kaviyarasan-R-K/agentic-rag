# Limits and FAQ

## Record and pipeline limits
A single record can be at most 1 MiB. Records above the limit are rejected with a ValidationError. A project can hold at most 50 pipelines.

## Delivery guarantees
Quillstream gives at-least-once delivery. After a crash some records may be delivered twice, so sinks should be idempotent, for example by using an upsert keyed on a record id. Exactly-once delivery is not supported.

## Ordering
Records with the same key are processed in order. There is no global ordering across keys or across partition groups.

## Throughput
In our internal benchmarks on a four core machine one worker processed roughly 20 thousand small records per second. Your numbers depend on record size, transforms and the sink.

## Supported platforms
Linux and macOS are fully supported. Windows support is experimental and some connectors are unavailable there.
