------------------------------- MODULE Pool -------------------------------
\* The internal thread pool of src/engine/pool.c: axl_pool_for, pool_work,
\* pool_main and axl_pool_destroy, the same protocol on POSIX threads and on
\* Win32 (SRW lock and condition variables, which may also wake spuriously).
\* One mutex, two condition variables with broadcast and (optionally)
\* spurious wakeups, a generation counter, chunk
\* claiming and shutdown. The caller runs Jobs jobs in sequence, works on
\* each itself, then destroys the pool. Task execution has a start and an
\* end so that work in flight is visible. Not a C11 memory-model proof: the
\* mutex is assumed to order every shared access it protects.
EXTENDS Naturals, FiniteSets
CONSTANTS Workers, Jobs, Size, Chunk, Spurious,
          BugNoBroadcast, BugEarlyReturn, BugRacyClaim, BugIfWait, BugNoStopBroadcast

ASSUME Workers >= 1 /\ Jobs >= 1 /\ Size >= 1 /\ Chunk >= 1   \* pool_for(0) returns at once
Caller == 0
Threads == 0..Workers
Ws == 1..Workers
None == Workers + 1   \* no thread holds the mutex

VARIABLES lock, pc, wake, gen, seen, job, total, next, done, stop,
          b, e, mine, running, exec, returned, event
vars == <<lock, pc, wake, gen, seen, job, total, next, done, stop,
          b, e, mine, running, exec, returned, event>>

Init == /\ lock = None
        /\ pc = [t \in Threads |-> IF t = Caller THEN "c_start" ELSE "m_lock"]
        /\ wake = [t \in Threads |-> "none"]   \* condition variable a thread waits on
        /\ gen = 0 /\ seen = [t \in Threads |-> 0]
        /\ job = 0 /\ total = 0 /\ next = 0 /\ done = 0 /\ stop = FALSE
        /\ b = [t \in Threads |-> 0] /\ e = [t \in Threads |-> 0]
        /\ mine = [t \in Threads |-> 0]
        /\ running = [t \in Threads |-> 0]       \* job whose task t is executing, 0 if none
        /\ exec = [j \in 1..Jobs |-> [i \in 0..(Size-1) |-> 0]]
        /\ returned = 0                          \* last job whose pool_for returned
        /\ event = "Init"

Min(x, y) == IF x < y THEN x ELSE y

\* ---- mutex and condition variables -----------------------------------------
Acquire(t, from, to) == /\ pc[t] = from /\ lock = None /\ lock' = t /\ pc' = [pc EXCEPT ![t] = to]
Release(t) == lock' = None
\* wait(cv): release the mutex atomically with joining the wait set
Wait(t, cv, then) == /\ lock' = None /\ wake' = [wake EXCEPT ![t] = cv]
                     /\ pc' = [pc EXCEPT ![t] = then]
Broadcast(cv) == wake' = [u \in Threads |-> IF wake[u] = cv THEN "woken" ELSE wake[u]]
\* a woken (or spuriously woken) waiter re-acquires the mutex before returning
Resume(t, from, to) == /\ pc[t] = from /\ (wake[t] = "woken" \/ Spurious)
                       /\ lock = None /\ lock' = t /\ wake' = [wake EXCEPT ![t] = "none"]
                       /\ pc' = [pc EXCEPT ![t] = to]

\* ---- pool_work (caller and workers) ----------------------------------------
\* "w_*" states return to ret(t) when the job has no chunk left.
Ret(t) == IF t = Caller THEN "c_lock_done" ELSE "m_lock"

WorkLock(t) == /\ Acquire(t, "w_lock", "w_claim")
               /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
               /\ event' = "WorkLock"

WorkClaim(t) ==
  /\ pc[t] = "w_claim" /\ lock = t
  /\ IF next >= total
     THEN /\ Release(t) /\ pc' = [pc EXCEPT ![t] = Ret(t)]
          /\ UNCHANGED <<b, e, next, mine>> /\ event' = "NoChunk"
     ELSE IF BugRacyClaim
          THEN \* reads next, drops the mutex, writes next later
               /\ b' = [b EXCEPT ![t] = next] /\ Release(t)
               /\ pc' = [pc EXCEPT ![t] = "w_racy"] /\ UNCHANGED <<e, next, mine>>
               /\ event' = "RacyRead"
          ELSE /\ b' = [b EXCEPT ![t] = next]
               /\ e' = [e EXCEPT ![t] = Min(next + Chunk, total)]
               /\ next' = Min(next + Chunk, total)
               /\ mine' = [mine EXCEPT ![t] = job]
               /\ Release(t) /\ pc' = [pc EXCEPT ![t] = "w_run"]
               /\ event' = IF t # Caller /\ seen[t] # gen THEN "StaleClaim" ELSE "Claimed"
  /\ UNCHANGED <<wake, gen, seen, job, total, done, stop, running, exec, returned>>

RacyWrite(t) ==
  /\ pc[t] = "w_racy" /\ lock = None
  /\ e' = [e EXCEPT ![t] = Min(b[t] + Chunk, total)]
  /\ next' = Min(b[t] + Chunk, total) /\ mine' = [mine EXCEPT ![t] = job]
  /\ pc' = [pc EXCEPT ![t] = "w_run"] /\ event' = "RacyWrite"
  /\ UNCHANGED <<lock, wake, gen, seen, job, total, done, stop, b, running, exec, returned>>

RunStart(t) ==
  /\ pc[t] = "w_run" /\ running' = [running EXCEPT ![t] = mine[t]]
  /\ pc' = [pc EXCEPT ![t] = "w_end"] /\ event' = "TaskStarted"
  /\ UNCHANGED <<lock, wake, gen, seen, job, total, next, done, stop, b, e, mine, exec, returned>>

RunEnd(t) ==
  /\ pc[t] = "w_end"
  /\ exec' = [exec EXCEPT ![mine[t]] =
                [i \in 0..(Size-1) |-> IF b[t] <= i /\ i < e[t] THEN @[i] + 1 ELSE @[i]]]
  /\ running' = [running EXCEPT ![t] = 0]
  /\ pc' = [pc EXCEPT ![t] = "w_lock_done"] /\ event' = "TaskEnded"
  /\ UNCHANGED <<lock, wake, gen, seen, job, total, next, done, stop, b, e, mine, returned>>

DoneLock(t) == /\ Acquire(t, "w_lock_done", "w_count")
               /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
               /\ event' = "DoneLock"

Count(t) ==
  /\ pc[t] = "w_count" /\ lock = t
  /\ done' = done + (e[t] - b[t])
  /\ IF done + (e[t] - b[t]) = total /\ ~BugNoBroadcast THEN Broadcast("done") ELSE UNCHANGED wake
  /\ Release(t) /\ pc' = [pc EXCEPT ![t] = "w_lock"] /\ event' = "Counted"
  /\ UNCHANGED <<gen, seen, job, total, next, stop, b, e, mine, running, exec, returned>>

\* ---- caller: pool_for for jobs 1..Jobs, then pool_destroy -------------------
CallerStart ==
  /\ pc[Caller] = "c_start"
  /\ IF job < Jobs THEN pc' = [pc EXCEPT ![Caller] = "c_lock_job"] ELSE pc' = [pc EXCEPT ![Caller] = "d_lock"]
  /\ event' = "CallerNext"
  /\ UNCHANGED <<lock, wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>

PublishLock == /\ Acquire(Caller, "c_lock_job", "c_publish")
               /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
               /\ event' = "PublishLock"

Publish ==
  /\ pc[Caller] = "c_publish" /\ lock = Caller
  /\ job' = job + 1 /\ total' = Size /\ next' = 0 /\ done' = 0 /\ gen' = gen + 1
  /\ Broadcast("work") /\ Release(Caller)
  /\ pc' = [pc EXCEPT ![Caller] = "w_lock"]   \* the caller works too
  /\ event' = "Published"
  /\ UNCHANGED <<seen, stop, b, e, mine, running, exec, returned>>

WaitLock == /\ Acquire(Caller, "c_lock_done", "c_check")
            /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
            /\ event' = "WaitLock"

CallerCheck ==
  /\ pc[Caller] = "c_check" /\ lock = Caller
  /\ IF done >= total \/ BugEarlyReturn
     THEN /\ Release(Caller) /\ returned' = job /\ pc' = [pc EXCEPT ![Caller] = "c_start"]
          /\ UNCHANGED wake /\ event' = "Returned"
     ELSE /\ Wait(Caller, "done", "c_waiting") /\ UNCHANGED returned /\ event' = "CallerWaits"
  /\ UNCHANGED <<gen, seen, job, total, next, done, stop, b, e, mine, running, exec>>

CallerResume ==
  /\ Resume(Caller, "c_waiting", IF BugIfWait THEN "c_return" ELSE "c_check")
  /\ UNCHANGED <<gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
  /\ event' = IF wake[Caller] = "woken" THEN "CallerWoken" ELSE "SpuriousWakeup"

\* if-wait: returns after any wakeup without re-checking
IfReturn == /\ pc[Caller] = "c_return" /\ lock = Caller /\ Release(Caller)
            /\ returned' = job /\ pc' = [pc EXCEPT ![Caller] = "c_start"] /\ event' = "Returned"
            /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec>>

DestroyLock == /\ Acquire(Caller, "d_lock", "d_stop")
               /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
               /\ event' = "DestroyLock"

Stop ==
  /\ pc[Caller] = "d_stop" /\ lock = Caller /\ stop' = TRUE
  /\ IF BugNoStopBroadcast THEN UNCHANGED wake ELSE Broadcast("work")
  /\ Release(Caller) /\ pc' = [pc EXCEPT ![Caller] = "d_join"] /\ event' = "StopSet"
  /\ UNCHANGED <<gen, seen, job, total, next, done, b, e, mine, running, exec, returned>>

Joined ==
  /\ pc[Caller] = "d_join" /\ \A w \in Ws : pc[w] = "exited"
  /\ pc' = [pc EXCEPT ![Caller] = "finished"] /\ event' = "Joined"
  /\ UNCHANGED <<lock, wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>

\* ---- workers: pool_main ---------------------------------------------------
MainLock(w) == /\ Acquire(w, "m_lock", "m_check")
               /\ UNCHANGED <<wake, gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
               /\ event' = "MainLock"

MainCheck(w) ==
  /\ pc[w] = "m_check" /\ lock = w
  /\ IF stop
     THEN /\ Release(w) /\ pc' = [pc EXCEPT ![w] = "exited"] /\ UNCHANGED <<wake, seen>>
          /\ event' = "WorkerExit"
     ELSE IF gen = seen[w]
          THEN /\ Wait(w, "work", "m_waiting") /\ UNCHANGED seen /\ event' = "WorkerWaits"
          ELSE /\ seen' = [seen EXCEPT ![w] = gen] /\ Release(w)
               /\ pc' = [pc EXCEPT ![w] = "w_lock"] /\ UNCHANGED wake /\ event' = "WorkerJoins"
  /\ UNCHANGED <<gen, job, total, next, done, stop, b, e, mine, running, exec, returned>>

MainResume(w) ==
  /\ Resume(w, "m_waiting", "m_check")
  /\ UNCHANGED <<gen, seen, job, total, next, done, stop, b, e, mine, running, exec, returned>>
  /\ event' = IF wake[w] = "woken" THEN "WorkerWoken" ELSE "SpuriousWakeup"

Step(t) == \/ WorkLock(t) \/ WorkClaim(t) \/ RacyWrite(t) \/ RunStart(t) \/ RunEnd(t)
           \/ DoneLock(t) \/ Count(t)
CallerStep == \/ CallerStart \/ PublishLock \/ Publish \/ WaitLock \/ CallerCheck \/ CallerResume
              \/ IfReturn \/ DestroyLock \/ Stop \/ Joined
WorkerStep(w) == \/ MainLock(w) \/ MainCheck(w) \/ MainResume(w)

Next == \/ CallerStep \/ \E t \in Threads : Step(t) \/ \E w \in Ws : WorkerStep(w)
Spec == Init /\ [][Next]_vars
\* Fairness per thread: a thread that can take a step infinitely often takes
\* one (strong fairness; the mutex is free only now and then). Spurious
\* wakeups stay possible but are never forced.
WokenCaller == CallerResume /\ wake[Caller] = "woken"
WokenWorker(w) == MainResume(w) /\ wake[w] = "woken"
Proc(t) == IF t = Caller
           THEN \/ CallerStart \/ PublishLock \/ Publish \/ WaitLock \/ CallerCheck \/ WokenCaller
                \/ IfReturn \/ DestroyLock \/ Stop \/ Joined \/ Step(Caller)
           ELSE \/ MainLock(t) \/ MainCheck(t) \/ WokenWorker(t) \/ Step(t)
Fair == Spec /\ \A t \in Threads : SF_vars(Proc(t))

\* ---- properties --------------------------------------------------------------
TypeOK == /\ lock \in Threads \cup {None} /\ next <= total /\ done <= total
\* No index is ever executed twice.
NoDuplicate == \A j \in 1..Jobs : \A i \in 0..(Size-1) : exec[j][i] <= 1
\* When pool_for returns, every index of its job ran exactly once.
Complete == \A j \in 1..returned : \A i \in 0..(Size-1) : exec[j][i] = 1
\* No task of a job still runs after its pool_for returned.
NoWorkAfterReturn == \A t \in Threads : running[t] = 0 \/ running[t] > returned
\* Every job returns, the pool shuts down and every worker exits.
Terminates == <>(pc[Caller] = "finished")

\* Witnesses (expected to be violated: the state is reachable).
NoStaleClaim == event # "StaleClaim"         \* a worker still in pool_work joins the next job
NoSpurious == event # "SpuriousWakeup"
NoCallerAlone == ~(returned >= 1 /\ \A w \in Ws : pc[w] \in {"m_waiting", "m_lock", "m_check"} /\ seen[w] = 0)
=============================================================================
