"""Bounded queue execution. Provider entrypoints supply stage handlers."""
import threading

def handler_input(job):
    payload=job.get("payload") or {}
    if not isinstance(payload,dict): raise ValueError("invalid job payload")
    return {**payload,**job}


def run_batch(queue, handlers, max_jobs=1, heartbeat_seconds=60):
    if not 1 <= max_jobs <= 100 or not 1 <= heartbeat_seconds <= 300:
        raise ValueError("invalid limits")
    stats={"completed":0,"failed":0,"lease_lost":0}
    for _ in range(max_jobs):
        job=queue.claim()
        if not job or not job.get("id"):
            break
        stop=threading.Event()
        lost=threading.Event()
        def renew():
            while not stop.wait(heartbeat_seconds):
                try:
                    if not queue.heartbeat(job):
                        lost.set()
                        return
                except Exception:
                    lost.set()
                    return
        thread=threading.Thread(target=renew,daemon=True)
        thread.start()
        try:
            handler=handlers.get(job["stage"])
            if handler is None:
                raise ValueError("unsupported stage")
            if not queue.heartbeat(job):
                lost.set()
            else:
                result=handler(handler_input(job),lost)
                if not lost.is_set() and queue.complete(job,result):
                    stats["completed"]+=1
                else:
                    lost.set()
        except Exception as exc:
            if not lost.is_set() and queue.fail(job,type(exc).__name__):
                stats["failed"]+=1
            else:
                lost.set()
        finally:
            stop.set()
            thread.join()
        if lost.is_set():
            stats["lease_lost"]+=1
            break
    return stats
