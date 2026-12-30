"""Atomic Redis transitions and the shared job field order for queue reads."""

from . import accounting_scripts as accounting

# One Redis namespace per deployment. Lists contain job IDs (schema v2).
# The old lists contained serialized objects. Use separate keys so a rolling
# restart cannot give a v1 worker an unreadable job, or vice versa.
BASE = """
local q = KEYS[1]
local function job(id) return q..':job:'..id end
local function list(p) return q..':p'..p end
local function stats(p) return q..':stats:'..p end
local function paused(p) return redis.call('EXISTS', q..':paused:'..p) == 1 end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2])/1000000
local function notify(reason) redis.call('PUBLISH', q..':wake', reason or 'work') end
local function event(id, status, message, code)
    local k = job(id)
    local fields = redis.call('HMGET',k,'worker_id','attempt','retry_count','owner')
    local entry = {
        timestamp=now, status=status,
        worker_id=fields[1] or nil, attempt=fields[2] or nil,
        retry_count=tonumber(fields[3] or '0'),
        error_message=message, error_code=code
    }
    redis.call('HSET', k, 'status', status, 'updated_at', now)
    if status=='running' or status=='retrying' or status=='yielded' then notify('progress:'..id) end
    redis.call('RPUSH', k..':history', cjson.encode(entry))
    redis.call('LTRIM', k..':history', -128, -1)
    redis.call('ZADD', q..':recent', now, id)
    redis.call('ZREMRANGEBYRANK', q..':recent', 0, -10001)
    local owner = fields[4]
    if owner then
        local recent = q..':recent:'..owner
        redis.call('ZADD', recent, now, id)
        redis.call('ZREMRANGEBYRANK', recent, 0, -1001)
        redis.call('EXPIRE', recent, redis.call('HGET', k, 'ttl'))
    end
end
local forecast
local function enqueue(id, p, front)
    if redis.call('HDEL', job(id), 'future') == 1 then
        redis.call('HINCRBY', stats(p), 'scheduled', -1)
        redis.call('ZREM', q..':deferred_deadlines', id)
    end
    redis.call(front and 'RPUSH' or 'LPUSH', list(p), id)
    redis.call('HSET', job(id), 'queued_at', now)
    if forecast==nil then forecast=redis.call('EXISTS',q..':forecast')==1 end
    if forecast and redis.call('HSETNX',job(id),'arrival',1)==1 then
        local arrivals = q..':arrivals:'..math.floor(now/30)
        redis.call('HINCRBY',arrivals,'jobs',1)
        local bytes=redis.call('HSTRLEN',job(id),'input')
        redis.call('HINCRBY',arrivals,'bytes',bytes)
        redis.call('HINCRBY',arrivals,bytes<1024 and 'small' or (bytes<1048576 and 'medium' or 'large'),1)
        redis.call('EXPIRE',arrivals,14*86400)
    end
    event(id, 'queued')
    notify()
end
local function defer_retry(id, ts)
    redis.call('ZADD',q..':delay',ts,id)
    if redis.call('HEXISTS',job(id),'arrival')==1 then
        redis.call('ZADD',q..':delay:retries',ts,id)
    end
    redis.call('HSET',job(id),'retry_at',ts)
end
local function remove_delay(id)
    redis.call('ZREM',q..':delay',id)
    redis.call('ZREM',q..':delay:retries',id)
    redis.call('HDEL',job(id),'retry_at')
end
local function route(id, p, scheduled)
    -- Only promotion from :delay may consume a new active slot. A dependency
    -- completing after scheduled_at must pass that same capacity check.
    if scheduled then
        redis.call('ZADD', q..':delay', scheduled, id)
        event(id, 'scheduled')
        notify()
    else
        enqueue(id, p, false)
    end
end
"""

# Only the exclusive device lease must survive execution. Report revisions
# fence selection at claim time and change normally during a healthy batch.
OWNERSHIP = """
local function owns_device(lock, owner)
    if not lock or lock == '' then return not owner or owner == '' end
    return owner and redis.call('GET',lock)==owner
end
"""

HEARTBEAT = BASE + accounting.HEARTBEAT
RECONCILE = BASE + accounting.RECONCILE
_METER = accounting.COMMON + accounting.AGGREGATE + accounting.PENDING

_FINISH = (
    _METER
    + """
local function release_dead(id)
    local k = job(id)
    redis.call('HDEL', k, 'input', 'inherited', 'in_dlq')
    local ttl = redis.call('HGET', k, 'ttl')
    if ttl and redis.call('EXISTS',q..':schedule:'..id)==0 then
        redis.call('EXPIRE', k, ttl)
    end
end
local function drop_forward(id)
    redis.call('DEL',job(id)..':forward')
    redis.call('HDEL',q..':forward_artifacts',id)
    redis.call('HDEL',q..':forward_owners',id)
end
local function finish(id, p, status, message, code, blocked)
    local k = job(id)
    local fields = redis.call('HMGET',k,'ttl','account_pending','group_key','group_id','callback_url','dedup',
                              'waiting_on','deadline')
    if fields[2] then finish_pending(id,status,fields[2]) end
    if fields[7] then
        -- A failed or cancelled prerequisite chain cannot start a series.
        redis.call('DEL',q..':schedule:'..id)
        redis.call('ZREM',q..':periodic',id)
        for _,parent in ipairs(cjson.decode(fields[7])) do
            local children = job(parent)..':children'
            if redis.call('SREM',children,id)==1 and redis.call('SCARD',children)==0 then
                -- No agent scan is needed to release the now-unreferenced
                -- copy. The parent's normal result retains its own TTL.
                drop_forward(parent)
            end
        end
        redis.call('HDEL',k,'pending_parents','waiting_on')
    end
    if fields[8] then redis.call('ZREM',q..':deferred_deadlines',id) end
    local ttl = tonumber(fields[1])
    redis.call('HSET', k, 'completed_at', now)
    if status == 'completed' then redis.call('HSET', k, 'progress', '1') end
    if redis.call('HDEL', k, 'future') == 1 then
        redis.call('HINCRBY', stats(p), 'scheduled', -1)
    end
    if message then redis.call('HSET', k, 'error_message', message) end
    if code then redis.call('HSET', k, 'error_code', code) end
    event(id, status, message, code)
    redis.call('HINCRBY', stats(p), status, 1)
    redis.call('HINCRBY', stats(p), 'outstanding', -1)
    -- Dependents are notified by a durable, bounded fan-out. A process
    -- crashing after this script cannot lose a dependency transition.
    local children = redis.call('SCARD', k..':children')
    if children > 0 then
        redis.call('LPUSH', q..':resolved', status..':'..id)
    end
    -- Standalone replay removes the dependency list. A skipped stage would
    -- bypass its unmet prerequisites and could evict the root failure.
    local retain = status == 'failed' and not blocked and not fields[7] and not (
        redis.call('HEXISTS',k,'source')==1 and redis.call('HEXISTS',k,'inherited')==0)
    if retain then
        local dlq = q..':dead'
        redis.call('HSET', k, 'in_dlq', 1)
        local length = redis.call('LPUSH', dlq, id)
        local limit = tonumber(redis.call('HGET', k, 'dlq_limit'))
        if length > limit then
            -- A configuration change can evict several jobs at once.
            for _,evicted in ipairs(redis.call('LRANGE', dlq, limit, -1)) do
                release_dead(evicted)
            end
            redis.call('LTRIM', dlq, 0, limit-1)
        end
    else
        redis.call('HDEL', k, 'input')
    end
    if fields[5] then
        redis.call('ZADD', q..':webhooks', now, id)
    end
    if redis.call('EXISTS',q..':schedule:'..id)==0 then
        if not retain then redis.call('EXPIRE', k, ttl) end
        redis.call('EXPIRE', k..':history', ttl)
    else
        redis.call('PERSIST',q..':result:'..id)
    end
    local dedup = fields[6]
    if dedup and redis.call('GET',dedup)==id and redis.call('EXISTS',q..':schedule:'..id)==0 then
        redis.call('EXPIRE', dedup, ttl)
    end
    local group = fields[3] or fields[4]
    if group then
        local g = q..':group:'..group
        if redis.call('DECR', g..':active') == 0 then
            redis.call('EXPIRE', g, ttl)
            redis.call('EXPIRE', g..':active', ttl)
        end
    end
    notify('result:'..id)
    if children>0 then notify('work') end
end
"""
)

_SUBMISSION = (
    BASE
    + _FINISH
    + accounting.SUBMIT
    + """
local function submit(id,task,input,data)
local k = job(id)
-- Redis clients can retry the identical EVALSHA after losing its reply.
-- The generated ID is stable across transport retries, even for requests
-- without an application idempotency key. Do not spend a second quota slot.
if redis.call('HEXISTS',k,'submitted_at') == 1 then return id end
local periodic = data.periodic
local replay = data.replay
local dedup
if data.dedup then
    dedup = q..':dedup:'..data.dedup
    local found = redis.call('GET', dedup)
    if found and redis.call('EXISTS',job(found))==1 then
        local expected = redis.call('HGET',job(found),'fingerprint')
        if expected ~= data.fingerprint then return 'conflict' end
        return found
    elseif found then
        redis.call('ZREM', q..':periodic', found)
        redis.call('DEL', q..':schedule:'..found, dedup)
    end
end
if replay then
    if redis.call('HGET', job(replay), 'status') ~= 'failed'
       or not redis.call('LPOS', q..':dead', replay) then return false end
end
if periodic then
    local due = redis.call('ZSCORE', q..':periodic', periodic)
    if not due or tonumber(due) > now then return false end
end
-- Decide the effective priority before checking its queue. Reserve a pending
-- slot only after capacity and dependencies have both passed.
local labels = submit_budget(data)
if labels==false then
    if periodic then redis.call('ZADD', q..':periodic', now+1, periodic) end
    return 'budget'
end
local p = data.priority
local future = data.scheduled_at > now
local delayed = tonumber(redis.call('HGET', stats(p), 'scheduled') or '0')
local active = tonumber(redis.call('HGET', stats(p), 'outstanding') or '0') - delayed
if (future and delayed >= data.schedule_capacity) or (not future and active >= data.capacity) then
    -- A full queue must not make all consumers spin on a past-due schedule.
    if periodic then redis.call('ZADD', q..':periodic', now+0.25, periodic) end
    return 'full'
end
local waiting, failed, inherited = {}, false, false
for _,parent in ipairs(data.parents) do
    local state = redis.call('HGET', job(parent), 'status')
    if not state or (redis.call('HGET',job(parent),'owner') or nil) ~= data.owner then return 'missing' end
    if state == 'failed' or state == 'cancelled' then failed = true end
    if data.source == parent and state == 'completed' then
        inherited = redis.call('GET', q..':result:'..parent)
        if not inherited then return 'missing' end
    end
    if state ~= 'completed' then waiting[#waiting+1] = parent end
end
if labels then reserve_pending(k,labels) end
if replay then
    redis.call('LREM', q..':dead', 1, replay)
    release_dead(replay)
    redis.call('HSET', job(replay), 'replayed_as', id)
    redis.call('HSET', k, 'replay_of', replay)
end
if periodic then
    local interval = tonumber(redis.call('HGET', q..':schedule:'..periodic, 'interval'))
    redis.call('ZADD', q..':periodic', now+interval, periodic)
    redis.call('HSET', k, 'schedule_id', periodic)
elseif data.interval and not failed then
    redis.call('HSET', q..':schedule:'..id, 'task', task, 'input', input,
               'interval', data.interval)
    if dedup then redis.call('HSET', q..':schedule:'..id, 'dedup', dedup) end
    if #waiting>0 then
        -- Recurrences are independent jobs. Arm the timer only after all
        -- prerequisites of the original request have succeeded.
        redis.call('HSET', q..':schedule:'..id, 'blocked', 1)
    else
        redis.call('ZADD', q..':periodic', math.max(data.scheduled_at,now)+data.interval, id)
    end
    redis.call('HSET', k, 'schedule_id', id)
end
redis.call('HSET', k, 'task', task, 'input', input, 'submitted_at', now,
    'priority', p, 'task_id', data.task_id, 'model', data.model,
    'task_type', data.task_type, 'handler', data.handler, 'queue', data.queue,
    'retry_count', 0, 'scheduled_at', data.scheduled_at, 'max_retries', data.max_retries,
    'dlq_limit', data.dlq_limit, 'ttl', data.ttl, 'capacity', data.capacity,
    'limits', cjson.encode(data.limits))
if data.batch_cap then redis.call('HSET', k, 'batch_cap', data.batch_cap) end
if data.checkpoint_progress then
    redis.call('HSET', k, 'checkpoint_progress',data.checkpoint_progress,'progress',data.checkpoint_progress)
end
for _,field in ipairs({'owner','tenant_id','team_id','project_id','user_id','group_key','traceparent','deadline'}) do
    if data[field] then redis.call('HSET',k,field,data[field]) end
end
if dedup then
    redis.call('SET', dedup, id)
    redis.call('HSET', k, 'dedup', dedup, 'fingerprint', data.fingerprint)
end
if data.source then redis.call('HSET', k, 'source', data.source) end
if data.artifact then redis.call('HSET',k,'artifact',data.artifact) end
if inherited then
    local ref = redis.call('HGET',job(data.source),'output_artifact')
    if ref then redis.call('HSET',k,'artifact',ref) end
end
if inherited then redis.call('HSET', k, 'input', inherited, 'inherited', 1) end
if data.callback_url then redis.call('HSET', k, 'callback_url', data.callback_url) end
if data.retry_strategy then
    redis.call('HSET', k, 'retry_strategy', data.retry_strategy, 'retry_max', data.retry_max)
    if data.retry_backoff then redis.call('HSET', k, 'retry_backoff', data.retry_backoff) end
end
if future then
    redis.call('HSET', k, 'future', 1)
    redis.call('HINCRBY', stats(p), 'scheduled', 1)
end
if data.group then
    local g = q..':group:'..(data.group_key or data.group)
    redis.call('ZADD', g, now, id)
    redis.call('INCR', g..':active')
    redis.call('PERSIST', g)
    redis.call('PERSIST', g..':active')
    redis.call('HSET', k, 'group_id', data.group)
end
redis.call('HINCRBY', stats(p), 'outstanding', 1)
redis.call('HINCRBY', stats(p), 'submitted', 1)
if data.deadline and (future or #waiting > 0) and not failed then
    redis.call('ZADD',q..':deferred_deadlines',data.deadline,id)
end
if failed then
    finish(id,p,'failed','Dependency did not complete successfully','DEPENDENCY_FAILED',true)
elseif #waiting > 0 then
    for _,parent in ipairs(waiting) do redis.call('SADD', job(parent)..':children', id) end
    redis.call('HSET', k, 'pending_parents', #waiting, 'waiting_on', cjson.encode(waiting))
    event(id, 'waiting')
    if data.deadline then notify() end
else
    route(id,p,future and data.scheduled_at)
end
return id
end
"""
)

SUBMIT = (
    _SUBMISSION
    + """
return submit(ARGV[1], ARGV[2], ARGV[3], cjson.decode(ARGV[4]))
"""
)

# Stop at the first rejection. A pipeline of independent scripts could accept
# later jobs after a rejection, violating the accepted-prefix SDK contract.
SUBMIT_BATCH = (
    _SUBMISSION
    + """
local out = {}
for i=1,#ARGV,4 do
    local clock = redis.call('TIME')
    now = tonumber(clock[1]) + tonumber(clock[2])/1000000
    local entry = submit(ARGV[i], ARGV[i+1], ARGV[i+2], cjson.decode(ARGV[i+3]))
    out[#out+1] = entry
    if entry == 'full' or entry == 'missing' or entry == 'conflict' or entry == 'budget' then break end
end
return out
"""
)

CANCEL_SCHEDULE = (
    BASE
    + """
local id = ARGV[1]
local periodic, schedule, k = q..':periodic', q..':schedule:'..id, job(id)
local due = tonumber(redis.call('ZSCORE',periodic,id))
if not due and (ARGV[2]=='invalid' or redis.call('HEXISTS',schedule,'blocked')==0) then
    return false
end
if ARGV[2]=='invalid' then
    -- Another agent may have consumed, deferred or cancelled it while we
    -- validated the template. Never re-create a cancelled schedule.
    if due > now then return false end
    if redis.call('EXISTS',schedule)==1 then
        redis.call('ZADD',periodic,now+60,id)
        return 1
    end
    -- A missing template cannot recover. Release the original job's
    -- persistent retention and deduplication just as cancellation would.
end
local dedup = redis.call('HGET',schedule,'dedup') or redis.call('HGET',k,'dedup')
if dedup and redis.call('GET',dedup)==id then redis.call('DEL',dedup) end
if redis.call('HEXISTS',k,'completed_at')==1 then
    local ttl = redis.call('HGET',k,'ttl')
    if redis.call('HEXISTS',k,'in_dlq')==0 then redis.call('EXPIRE',k,ttl) end
    redis.call('EXPIRE',k..':history',ttl)
    redis.call('EXPIRE',q..':result:'..id,ttl)
end
redis.call('DEL',schedule)
redis.call('ZREM',periodic,id)
return 1
"""
)

DUE = """
local function next_due()
    if redis.call('LLEN',q..':resolved') > 0 then return '0' end
    local wait
    for _,key in ipairs({q..':delay',q..':periodic',q..':deferred_deadlines'}) do
        local row = redis.call('ZRANGE',key,0,0,'WITHSCORES')
        if #row > 0 then
            local delay = tonumber(row[2])-now
            if not wait or delay<wait then wait=delay end
        end
    end
    if not wait then return false end
    return tostring(wait)
end
"""

# Move due jobs and resolve dependencies in bounded chunks. Peek skips
# paused lists without removing jobs that do not fit the requesting GPU.
PEEK = (
    BASE
    + _FINISH
    + DUE
    + """
local limit, offset = tonumber(ARGV[1]), tonumber(ARGV[2])
-- Blocked jobs never appear in the scheduler's ready scan. Expire them
-- atomically and release their pending budget even if the parent is stuck.
local expired = redis.call('ZRANGEBYSCORE',q..':deferred_deadlines','-inf',now,'LIMIT',0,128)
local missed = {}
for _,id in ipairs(expired) do
    local state = redis.call('HMGET',job(id),'status','priority')
    if state[1]=='scheduled' or state[1]=='waiting' then
        if state[1]=='scheduled' then remove_delay(id) end
        missed[#missed+1] = redis.call('HGET',job(id),'task')
        finish(id,state[2],'failed','Deadline elapsed in the queue','DEADLINE_EXCEEDED')
    else
        redis.call('ZREM',q..':deferred_deadlines',id)
    end
end
local function overdue(id)
    -- When more than one page expires together, do not promote the tail.
    return #expired==128 and (tonumber(redis.call('ZSCORE',q..':deferred_deadlines',id)) or math.huge)<=now
end
for n=1,128 do
    local parent = redis.call('LINDEX', q..':resolved', -1)
    if not parent then break end
    local state, parent_id = string.match(parent, '^([^:]+):(.+)$')
    local id = redis.call('SPOP', job(parent_id)..':children')
    if not id then
        redis.call('RPOP', q..':resolved')
        drop_forward(parent_id)
    elseif redis.call('HGET', job(id), 'status') == 'waiting' and not overdue(id) then
        local p = redis.call('HGET', job(id), 'priority')
        if state ~= 'completed' then
            finish(id,p,'failed','Dependency did not complete successfully','DEPENDENCY_FAILED')
        else
            if redis.call('HGET', job(id), 'source') == parent_id then
                local payload = redis.call('GET',job(parent_id)..':forward')
                local ref = redis.call('HGET',q..':forward_artifacts',parent_id)
                            or redis.call('HGET',job(parent_id),'output_artifact')
                if ref then redis.call('HSET',job(id),'artifact',ref) end
                if payload then redis.call('HSET',job(id),'input',payload,'inherited',1)
                else finish(id,p,'failed','Parent result unavailable','DEPENDENCY_FAILED') end
            end
            if redis.call('HGET',job(id),'status')=='waiting' and
               redis.call('HINCRBY', job(id), 'pending_parents', -1) == 0 then
                redis.call('HDEL',job(id),'pending_parents','waiting_on')
                local scheduled = redis.call('HEXISTS',job(id),'future')==1
                if not scheduled then redis.call('ZREM',q..':deferred_deadlines',id) end
                local start = scheduled and redis.call('HGET',job(id),'scheduled_at')
                local template=q..':schedule:'..id
                if redis.call('HDEL',template,'blocked')==1 then
                    local interval=tonumber(redis.call('HGET',template,'interval'))
                    if interval and interval>0 and interval<math.huge then
                        local due=math.max(tonumber(start) or now,now)+interval
                        redis.call('ZADD',q..':periodic',due,id)
                    else
                        -- A damaged timer must not strand the released job.
                        redis.call('DEL',template)
                    end
                end
                route(id,p,start)
            end
        end
    end
end
for _,id in ipairs(redis.call('ZRANGEBYSCORE', q..':delay','-inf',now,'LIMIT',0,128)) do
    local p = redis.call('HGET', job(id), 'priority')
    local cap = tonumber(redis.call('HGET',job(id),'capacity'))
    local used = tonumber(redis.call('HGET',stats(p),'outstanding') or 0)
    local future = tonumber(redis.call('HGET',stats(p),'scheduled') or 0)
    if overdue(id) or (cap and used-future>=cap and redis.call('HEXISTS',job(id),'future')==1) then
        redis.call('ZADD',q..':delay',now+0.1,id)
    else
        remove_delay(id)
        enqueue(id,p,false)
    end
end
local due = redis.call('ZRANGEBYSCORE', q..':periodic','-inf',now,'LIMIT',0,32)
local count, rows = 0, {}
for i=3,#ARGV do
    local p = ARGV[i]
    if not paused(p) then
        local size = redis.call('LLEN', list(p))
        count = count+size
        if size > 0 and limit > 0 then
            local ids = redis.call('LRANGE', list(p), -offset-limit, -offset-1)
            for n=#ids,1,-1 do
                local id = ids[n]
                local data = redis.call('HMGET',job(id),'task','queued_at','attempt')
                rows[#rows+1] = {id,data[1],data[2],p,data[3] or ''}
            end
        end
    end
end
return {count, rows, due, next_due(), missed}
"""
)

CLAIM = (
    BASE
    + _METER
    + accounting.DEVICE
    + accounting.CLAIM
    + """
-- One bounded command shares the dispatch metadata and ownership snapshot.
-- Only the ID and attempt token vary. Never collapse rejected slots.
local worker=ARGV[1]
local owns = (ARGV[7] == '' or redis.call('GET',ARGV[7]) == ARGV[8])
         and (ARGV[9] == '' or redis.call('GET',ARGV[9]) == ARGV[10])
local enabled = accounting()
local function reply(k,p,metered)
    local response = redis.call('HMGET', k, 'task', 'input', 'queue_time', 'inherited')
    response[5],response[6]=p=='4' and p or false,metered and 1 or false
    return response
end
-- Redis may retry a whole pipeline after losing its replies. A chunk
-- with no admitted jobs has no matching lease to recognise the retry by.
-- Keep one short-lived marker per bounded command, including empty chunks.
-- The first token identifies its chunk independently of the shared dispatch.
local marker=q..':claim:'..ARGV[13]
local replay=owns and not redis.call('SET',marker,1,'EX',math.max(60,math.ceil(tonumber(ARGV[4]))),'NX')
local function claim(id, token)
    local k = job(id)
    local state = redis.call('HMGET',k,'status','attempt','priority')
    local p = state[3]
    if replay or state[2]==token then
        if state[1]~='running' or state[2]~=token then return false end
        local held=redis.call('HMGET',k,'worker_id','dispatch','handler','reservation')
        if held[1]~=worker or held[2]~=ARGV[6]..':'..held[3]
           or tonumber(redis.call('ZSCORE',q..':processing',id) or 0)<=now then return false end
        return reply(k,p,held[4])
    end
    if state[1] ~= 'queued' then return false end
    if paused(p) then return false end
    local spec = redis.call('HMGET', k, 'limits', 'handler', 'batch_cap','account_pending','queue','queued_at','retry_count')
    if ARGV[11] ~= '' and ARGV[11] ~= spec[5] then return false end
    local caps = cjson.decode(spec[1])
    -- One field per active dispatch. Losing an individual claim must not
    -- free its handler's batch slot until the last member has left running.
    local batches = q..':batches:'..spec[2]
    -- One low-level claim call can contain several handlers. Their slots,
    -- accounting reservations and batch widths must remain independent.
    local dispatch = ARGV[6]..':'..spec[2]
    local batch_cap = tonumber(ARGV[3])
    if spec[3] then
        local requested = tonumber(spec[3])
        batch_cap = batch_cap > 0 and math.min(batch_cap, requested) or requested
    end
    if batch_cap > 0 and redis.call('HLEN', batches) - redis.call('HEXISTS', batches, dispatch) >= batch_cap then
        return false
    end
    local cap = tonumber(ARGV[2])
    if cap > 0 then
        local handler = 'handler:'..spec[2]
        if (caps[handler] or 0) > 0 then cap = math.min(cap,caps[handler]) end
        caps[handler] = cap
    end
    for key,maximum in pairs(caps) do
        local used = tonumber(redis.call('HGET', q..':usage', key) or '0')
        if maximum > 0 and used >= maximum then return false end
    end
    if not admission(k,id,p,worker,ARGV[5],enabled,spec[4],dispatch) then return false end
    for key,_ in pairs(caps) do redis.call('HINCRBY',q..':usage',key,1) end
    local wait = now-tonumber(spec[6])
    redis.call('HINCRBY', batches, dispatch, 1)
    redis.call('HSET',k,'worker_id',worker,'attempt',token,'started_at',now,'queue_time',wait,
               'dispatch',dispatch,'gpu_lock',ARGV[7],'gpu_owner',ARGV[8])
    redis.call('HDEL', k, 'error_code', 'error_message', 'execution_time')
    redis.call('HSET', q..':running', id, cjson.encode({worker_id=worker,attempt=token,
        started_at=now,priority=tonumber(p),retry_count=tonumber(spec[7])}))
    redis.call('ZADD', q..':processing', now+tonumber(ARGV[4]), id)
    redis.call('HINCRBY', stats(p), 'running', 1)
    redis.call('HINCRBYFLOAT', stats(p), 'wait', wait)
    redis.call('HINCRBY', stats(p), 'starts', 1)
    event(id, 'running')
    return reply(k,p,enabled)
end
local results = {}
for i=12,#ARGV,2 do
    results[#results+1] = owns and claim(ARGV[i],ARGV[i+1]) or false
end
return results
"""
)

RENEW = (
    BASE
    + OWNERSHIP
    + """
local lost = {}
local ttl = tonumber(ARGV[1])
for i=2,#ARGV,2 do
    local id,token = ARGV[i],ARGV[i+1]
    local deadline = redis.call('ZSCORE', q..':processing', id)
    local held = redis.call('HMGET',job(id),'attempt','reservation','gpu_lock','gpu_owner')
    if deadline and tonumber(deadline) > now and held[1]==token and owns_device(held[3],held[4]) then
        if ttl>0 then
            redis.call('ZADD', q..':processing', now+ttl, id)
            if held[2] then
                local device = cjson.decode(held[2]).device
                if device then
                    local key = q..':account:device:'..device
                    local raw = redis.call('GET',key)
                    local d = raw and cjson.decode(raw)
                    if d and not d.heartbeat then
                        d.expiry=now+ttl
                        redis.call('SET',key,cjson.encode(d))
                    end
                end
            end
        end
    else
        lost[#lost+1] = id
    end
end
return lost
"""
)

# Capture the enqueue identity alongside each ID before any agent can claim
# and release it. Keep the oldest entries first for LREM from the tail.
CLEAR_SNAPSHOT = """
local ids=redis.call('LRANGE',KEYS[1]..':p'..ARGV[1],0,-1)
local rows={}
for i=#ids,1,-1 do
    local stamp=redis.call('HMGET',KEYS[1]..':job:'..ids[i],'queued_at','attempt')
    rows[#rows+1]={ids[i],ARGV[1],stamp[1] or '',stamp[2] or ''}
end
return rows
"""

# All exits from running share the same compare-and-set. The old owner
# cannot write a result, decrement counters or release the next attempt.
TRANSITION = (
    BASE
    + OWNERSHIP
    + _FINISH
    + accounting.DEVICE
    + accounting.SETTLE
    + """
local id, mode, token = ARGV[1], ARGV[2], ARGV[3]
local k = job(id)
local status = redis.call('HGET', k, 'status')
local p = redis.call('HGET', k, 'priority')
local cancelling = mode == 'cancel' or mode == 'clear'
if mode == 'expire_queued' then
    -- A failed admission cannot prevent expiry. Never disturb a newer owner.
    if status ~= 'queued' or redis.call('LREM',list(p),-1,id)~=1 then return false end
    finish(id,p,'failed',ARGV[5],ARGV[6])
    return 'failed'
end
if mode == 'clear' then
    if status ~= 'queued' or p ~= ARGV[3] then return false end
    local stamp=redis.call('HMGET',k,'queued_at','attempt')
    if (stamp[1] or '') ~= ARGV[4] or (stamp[2] or '') ~= ARGV[5] then return false end
end
if status == 'running' then
    local expiry = tonumber(redis.call('ZSCORE',q..':processing',id) or '0')
    if mode == 'reap' then
        if expiry > now then return false end
        redis.call('HINCRBY',stats(p),'lost_leases',1)
    elseif not cancelling then
        local held = redis.call('HMGET',k,'attempt','gpu_lock','gpu_owner')
        if expiry <= now or token ~= held[1] then return false end
        -- A worker may still surrender its own claim after losing a GPU.
        if mode ~= 'release' and not owns_device(held[2],held[3]) then return false end
    end
    local spec = redis.call('HMGET', k, 'limits', 'handler', 'dispatch','reservation')
    if ARGV[12] and ARGV[12]~='' and ARGV[12]~=spec[3] then return false end
    local elapsed = tonumber(ARGV[9]) or math.max(0,now-tonumber(redis.call('HGET',k,'started_at')))
    if spec[3] then
        local batches = q..':batches:'..spec[2]
        if spec[4] then
            local last = redis.call('HGET',batches,spec[3]) == '1'
            settle(id,k,mode,spec[3],last,elapsed,ARGV[11],spec[4])
        end
        if redis.call('HINCRBY', batches, spec[3], -1) == 0 then
            redis.call('HDEL', batches, spec[3])
        end
        redis.call('HDEL', k, 'dispatch','gpu_lock','gpu_owner')
    end
    local caps = cjson.decode(spec[1])
    for key,_ in pairs(caps) do
        if redis.call('HINCRBY',q..':usage',key,-1) == 0 then redis.call('HDEL',q..':usage',key) end
    end
    redis.call('HDEL', q..':running', id)
    redis.call('ZREM', q..':processing', id)
    redis.call('HSET', k, 'execution_time', elapsed)
    redis.call('HINCRBY', stats(p), 'running', -1)
    redis.call('HINCRBY', stats(p), 'finishes', 1)
    redis.call('HINCRBYFLOAT', stats(p), 'elapsed', elapsed)
elseif not cancelling then
    return false
elseif status == 'queued' then
    redis.call('LREM',list(p),-1,id)
elseif status == 'scheduled' or status == 'retrying' then
    remove_delay(id)
elseif status ~= 'waiting' then
    return false
end

if cancelling or mode=='cancelled' then
    -- Previous failures stay in history. They are not the terminal outcome.
    redis.call('HDEL',k,'error_code','error_message')
    finish(id, p, 'cancelled')
    return 'cancelled'
end
if mode == 'completed' then
    if ARGV[10] and ARGV[10]~='' then redis.call('HSET', k, 'output_artifact', ARGV[10]) end
    redis.call('SET', KEYS[2], ARGV[4], 'EX', redis.call('HGET',k,'ttl'))
    if redis.call('SCARD',k..':children')>0 then
        redis.call('SET',k..':forward',ARGV[4])
        -- The parent result can expire before an agent resolves the children.
        local owner=redis.call('HGET',k,'owner')
        if owner then redis.call('HSET',q..':forward_owners',id,owner) end
        if ARGV[10] and ARGV[10]~='' then
            redis.call('HSET',q..':forward_artifacts',id,ARGV[10])
        end
    end
    finish(id, p, 'completed')
    if ARGV[13]=='local_result' then
        return {'completed',redis.call('HMGET',k,'task_id','queue_time','retry_count',
                         'worker_id','started_at','completed_at','execution_time')}
    end
    return 'completed'
end
-- An attempt's progress may be ahead of its durable checkpoint. Only
-- committed progress can carry over into a fresh attempt.
local function restore_progress()
    local saved = redis.call('HGET', k, 'checkpoint_progress')
    if saved then redis.call('HSET', k, 'progress', saved)
    else redis.call('HDEL', k, 'progress') end
end
if mode == 'yield' or mode == 'release' then
    if mode == 'yield' then
        redis.call('HSET', k, 'task', ARGV[4])
        if ARGV[10]~='' then redis.call('HSET', k, 'checkpoint_progress', ARGV[10])
        else redis.call('HDEL', k, 'checkpoint_progress') end
        event(id, 'yielded')
    end
    restore_progress()
    enqueue(id, p, mode == 'release')
    return 'queued'
end
local message, code = ARGV[5], ARGV[6]
local tries = tonumber(redis.call('HGET', k, 'retry_count'))
if ARGV[7] == '1' and tries < tonumber(redis.call('HGET',k,'max_retries')) then
    restore_progress()
    redis.call('HINCRBY', k, 'retry_count', 1)
    redis.call('HINCRBY',stats(p),'retries',1)
    redis.call('HSET', k, 'error_message',message,'error_code',code)
    local strategy = redis.call('HGET',k,'retry_strategy')
    local base = tonumber(redis.call('HGET',k,'retry_backoff') or ARGV[8])
    local factor = 2^math.min(tries,30)
    if strategy=='linear' then factor=tries+1
    elseif strategy=='fixed' then factor=1
    elseif strategy=='immediate' then factor=0 end
    local delay = math.min(tonumber(redis.call('HGET',k,'retry_max') or '60'),base*factor)
    event(id,'retrying',message,code)
    if delay > 0 and mode ~= 'reap' then
        local deadline = tonumber(redis.call('HGET',k,'deadline'))
        local retry_at = math.min(now+delay,deadline or math.huge)
        defer_retry(id,retry_at)
        notify()
    else
        enqueue(id, p, mode=='reap')
    end
    return 'retrying'
end
finish(id, p, 'failed', message, code)
return 'failed'
"""
)

INFO = (
    "status",
    "task_id",
    "priority",
    "task_type",
    "model",
    "queue",
    "handler",
    "submitted_at",
    "updated_at",
    "started_at",
    "completed_at",
    "worker_id",
    "retry_count",
    "error_message",
    "error_code",
    "queue_time",
    "execution_time",
    "scheduled_at",
    "retry_at",
    "group_id",
    "schedule_id",
    "replay_of",
    "replayed_as",
    "progress",
    "tenant_id",
    "team_id",
    "project_id",
    "user_id",
    "budget_reason",
)
TIMES = {key for key in INFO if key.endswith("_at")} | {
    "queue_time",
    "execution_time",
    "progress",
}


READY_RESULTS = (
    BASE
    + """
local ready = {}
for i, id in ipairs(ARGV) do
    local k = job(id)
    local status = redis.call('HGET', k, 'status')
    if status=='completed' then
        local raw=redis.call('GET',q..':result:'..id)
        if raw then
            ready[#ready+1]={i,redis.call('HMGET',k,'task_id','queue_time','retry_count',
                                    'worker_id','started_at','completed_at','execution_time'),raw}
        end
    elseif status == 'failed' or status == 'cancelled' then
        ready[#ready+1] = {
            i, redis.call('HMGET', k, """
    + ",".join(repr(field) for field in INFO)
    + """),
            redis.call('GET', q..':result:'..id)
        }
    end
end
return ready
"""
)
