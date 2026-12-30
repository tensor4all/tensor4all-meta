# CUDA ownership and completion

## Trace one operation

Identify the creating runtime, device, active context, stream, owner of every input and output, and the event or API call proving completion. Check the resolved API's synchronization and lifetime guarantees before using raw pointers or adding waits.

- Prefer typed transfer operations when they cover the required buffer range and completion semantics. Preserve pending handles and surface transfer errors through the documented completion call.
- Record whether host memory is page-locked (pinned) or pageable. Check the transfer API's requirements. A call returning alone does not establish overlap or completion.
- Keep raw copy buffers alive and stable until the transfer completes. Prevent writes to upload sources and reads or writes to download destinations while in flight. Cover early returns and errors after enqueue. If the caller cannot retain a buffer, use owned staging storage with a verified release point.
- An early return on empty output can silently accept a foreign runtime's destination. If ownership is required, validate before returning. Test [0, 2] times [2, 3] with output [0, 3] on the owning and a foreign runtime. Check the nonempty case too. A matching device ordinal alone may not establish compatibility.
- For custom kernels, check context ownership during module lookup and launch. Keep module and buffer resources valid through execution. Verify ordering across streams explicitly.

## Decide whether a wait is redundant

Consider this sequence on one stream.

```text
enqueue computation
read status on host, blocking until the computation completes
if successful, enqueue publication kernel
return output to consumer
```

An additional wait immediately after the blocking read can be redundant. That read cannot prove completion of the later publication kernel. Establish a dependency at the consumer or wait when its contract requires completed output. A device-side consumer on the same ordered stream may need no host wait.

An asynchronous error can surface at a later API call. In a diagnostic run, establish a clean completion point before the suspect operation, check submission errors and synchronize the relevant stream immediately afterward. Isolate concurrent work before attributing the failure. Remove diagnostic waits before measuring throughput.

When replacing a custom operation, check whether it respects stop flags, partial ranges, failure status and unchanged outputs on skipped work. Compare transfer calls, bytes in each direction, synchronization points and total time over the same iterations. If no compatible GPU is available, specify which checks ran and which device behavior remains unverified.
