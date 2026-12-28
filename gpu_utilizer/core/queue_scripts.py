"""Atomic Redis transitions and the shared job field order for queue reads."""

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
    local entry = {
        timestamp=now, status=status,
        worker_id=redis.call('HGET', k, 'worker_id') or nil,
        attempt=redis.call('HGET', k, 'attempt') or nil,
        retry_count=tonumber(redis.call('HGET', k, 'retry_count') or '0'),
        error_message=message, error_code=code
    }
    redis.call('HSET', k, 'status', status, 'updated_at', now)
    if status=='running' or status=='retrying' or status=='yielded' then notify('progress:'..id) end
    redis.call('RPUSH', k..':history', cjson.encode(entry))
    redis.call('LTRIM', k..':history', -128, -1)
    redis.call('ZADD', q..':recent', now, id)
    redis.call('ZREMRANGEBYRANK', q..':recent', 0, -10001)
end
local function enqueue(id, p, front)
    if redis.call('HDEL', job(id), 'future') == 1 then
        redis.call('HINCRBY', stats(p), 'scheduled', -1)
    end
    redis.call(front and 'RPUSH' or 'LPUSH', list(p), id)
    redis.call('HSET', job(id), 'queued_at', now)
    event(id, 'queued')
    notify()
end
local function route(id, p)
    local ts = tonumber(redis.call('HGET', job(id), 'scheduled_at') or '0')
    if ts > now then
        redis.call('ZADD', q..':delay', ts, id)
        event(id, 'scheduled')
        notify()
    else
        enqueue(id, p, false)
    end
end
"""

_FINISH = """
local function release_dead(id)
    local k = job(id)
    redis.call('HDEL', k, 'input', 'inherited', 'in_dlq')
    local ttl = redis.call('HGET', k, 'ttl')
    if ttl and redis.call('EXISTS',q..':schedule:'..id)==0 then
        redis.call('EXPIRE', k, ttl)
    end
end
local function finish(id, p, status, message, code)
    local k = job(id)
    local ttl = tonumber(redis.call('HGET', k, 'ttl'))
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
    -- A skipped pipeline stage without its source payload cannot be replayed.
    -- It must not evict the failed source that an operator can still retry.
    local retain = status == 'failed' and not (code == 'DEPENDENCY_FAILED' and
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
    if redis.call('HGET', k, 'callback_url') then
        redis.call('ZADD', q..':webhooks', now, id)
    end
    if redis.call('EXISTS',q..':schedule:'..id)==0 then
        if not retain then redis.call('EXPIRE', k, ttl) end
        redis.call('EXPIRE', k..':history', ttl)
    else
        redis.call('PERSIST',q..':result:'..id)
    end
    local dedup = redis.call('HGET', k, 'dedup')
    if dedup and redis.call('GET',dedup)==id and redis.call('EXISTS',q..':schedule:'..id)==0 then
        redis.call('EXPIRE', dedup, ttl)
    end
    local group = redis.call('HGET', k, 'group_id')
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

_SUBMISSION = (
    BASE
    + _FINISH
    + """
local function submit(id,task,input,data)
local p, k = data.priority, job(id)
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
    if not state then return 'missing' end
    if state == 'failed' or state == 'cancelled' then failed = true end
    if data.source == parent and state == 'completed' then
        inherited = redis.call('GET', q..':result:'..parent)
        if not inherited then return 'missing' end
    end
    if state ~= 'completed' then waiting[#waiting+1] = parent end
end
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
elseif data.interval then
    redis.call('HSET', q..':schedule:'..id, 'task', task, 'input', input,
               'interval', data.interval)
    if dedup then redis.call('HSET', q..':schedule:'..id, 'dedup', dedup) end
    redis.call('ZADD', q..':periodic', math.max(data.scheduled_at,now)+data.interval, id)
    redis.call('HSET', k, 'schedule_id', id)
end
redis.call('HSET', k, 'task', task, 'input', input, 'submitted_at', now,
    'priority', p, 'task_id', data.task_id, 'model', data.model,
    'task_type', data.task_type, 'handler', data.handler, 'queue', data.queue,
    'retry_count', 0, 'scheduled_at', data.scheduled_at, 'max_retries', data.max_retries,
    'dlq_limit', data.dlq_limit, 'ttl', data.ttl, 'limits', cjson.encode(data.limits))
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
    redis.call('HSET', k, 'future', 1, 'capacity', data.capacity)
    redis.call('HINCRBY', stats(p), 'scheduled', 1)
end
if data.group then
    local g = q..':group:'..data.group
    redis.call('ZADD', g, now, id)
    redis.call('INCR', g..':active')
    redis.call('PERSIST', g)
    redis.call('PERSIST', g..':active')
    redis.call('HSET', k, 'group_id', data.group)
end
redis.call('HINCRBY', stats(p), 'outstanding', 1)
redis.call('HINCRBY', stats(p), 'submitted', 1)
if failed then
    finish(id,p,'failed','Dependency did not complete successfully','DEPENDENCY_FAILED')
elseif #waiting > 0 then
    for _,parent in ipairs(waiting) do redis.call('SADD', job(parent)..':children', id) end
    redis.call('HSET', k, 'pending_parents', #waiting)
    event(id, 'waiting')
else
    route(id,p)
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
    if entry == 'full' or entry == 'missing' or entry == 'conflict' then break end
end
return out
"""
)

DUE = """
local function next_due()
    if redis.call('LLEN',q..':resolved') > 0 then return '0' end
    local wait
    for _,key in ipairs({q..':delay',q..':periodic'}) do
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
for n=1,128 do
    local parent = redis.call('LINDEX', q..':resolved', -1)
    if not parent then break end
    local state, parent_id = string.match(parent, '^([^:]+):(.+)$')
    local id = redis.call('SPOP', job(parent_id)..':children')
    if not id then
        redis.call('RPOP', q..':resolved')
        redis.call('DEL',job(parent_id)..':forward')
        redis.call('HDEL',q..':forward_artifacts',parent_id)
    elseif redis.call('HGET', job(id), 'status') == 'waiting' then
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
                route(id,p)
            end
        end
    end
end
for _,id in ipairs(redis.call('ZRANGEBYSCORE', q..':delay','-inf',now,'LIMIT',0,128)) do
    local p = redis.call('HGET', job(id), 'priority')
    local cap = tonumber(redis.call('HGET',job(id),'capacity'))
    local used = tonumber(redis.call('HGET',stats(p),'outstanding') or 0)
    local future = tonumber(redis.call('HGET',stats(p),'scheduled') or 0)
    if cap and used-future>=cap and redis.call('HEXISTS',job(id),'future')==1 then
        redis.call('ZADD',q..':delay',now+0.1,id)
    else
        redis.call('ZREM', q..':delay', id)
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
                rows[#rows+1] = {id,redis.call('HGET',job(id),'task')}
            end
        end
    end
end
return {count, rows, due, next_due()}
"""
)

CLAIM = (
    BASE
    + """
local id,worker,token = ARGV[1],ARGV[2],ARGV[3]
local k = job(id)
if redis.call('HGET',k,'status') ~= 'queued' then return false end
local p = redis.call('HGET',k,'priority')
if paused(p) then return false end
local caps = cjson.decode(redis.call('HGET', k, 'limits'))
local cap = tonumber(ARGV[5])
if cap > 0 then
    local handler = 'handler:'..redis.call('HGET',k,'handler')
    if (caps[handler] or 0) > 0 then cap = math.min(cap,caps[handler]) end
    caps[handler] = cap
end
for key,maximum in pairs(caps) do
    local used = tonumber(redis.call('HGET', q..':usage', key) or '0')
    if maximum > 0 and used >= maximum then return false end
end
if redis.call('LREM', list(p), -1, id) ~= 1 then return false end
for key,_ in pairs(caps) do redis.call('HINCRBY',q..':usage',key,1) end
local wait = now-tonumber(redis.call('HGET',k,'queued_at'))
redis.call('HSET',k,'worker_id',worker,'attempt',token,'started_at',now,'queue_time',wait)
redis.call('HDEL', k, 'error_code', 'error_message')
redis.call('HSET', q..':running', id, cjson.encode({worker_id=worker,attempt=token,
    started_at=now,priority=tonumber(p),retry_count=tonumber(redis.call('HGET',k,'retry_count'))}))
redis.call('ZADD', q..':processing', now+tonumber(ARGV[4]), id)
redis.call('HINCRBY', stats(p), 'running', 1)
redis.call('HINCRBYFLOAT', stats(p), 'wait', wait)
redis.call('HINCRBY', stats(p), 'starts', 1)
event(id, 'running')
return redis.call('HMGET', k, 'task', 'input', 'queue_time', 'inherited')
"""
)

RENEW = (
    BASE
    + """
local lost = {}
local ttl = tonumber(ARGV[1])
for i=2,#ARGV,2 do
    local id,token = ARGV[i],ARGV[i+1]
    local deadline = redis.call('ZSCORE', q..':processing', id)
    if deadline and tonumber(deadline) > now and redis.call('HGET',job(id),'attempt')==token then
        if ttl>0 then redis.call('ZADD', q..':processing', now+ttl, id) end
    else
        lost[#lost+1] = id
    end
end
return lost
"""
)

# All exits from running share the same compare-and-set. The old owner
# cannot write a result, decrement counters or release the next attempt.
TRANSITION = (
    BASE
    + _FINISH
    + """
local id, mode, token = ARGV[1], ARGV[2], ARGV[3]
local k = job(id)
local status = redis.call('HGET', k, 'status')
local p = redis.call('HGET', k, 'priority')
local cancelling = mode == 'cancel' or mode == 'clear'
if mode == 'clear' and status ~= 'queued' then return false end
if status == 'running' then
    local expiry = tonumber(redis.call('ZSCORE',q..':processing',id) or '0')
    if mode == 'reap' then
        if expiry > now then return false end
        redis.call('HINCRBY',stats(p),'lost_leases',1)
    elseif not cancelling then
        if expiry <= now or token ~= redis.call('HGET',k,'attempt') then return false end
    end
    local caps = cjson.decode(redis.call('HGET',k,'limits'))
    for key,_ in pairs(caps) do
        if redis.call('HINCRBY',q..':usage',key,-1) == 0 then redis.call('HDEL',q..':usage',key) end
    end
    redis.call('HDEL', q..':running', id)
    redis.call('ZREM', q..':processing', id)
    local elapsed = tonumber(ARGV[9]) or math.max(0,now-tonumber(redis.call('HGET',k,'started_at')))
    redis.call('HSET', k, 'execution_time', elapsed)
    redis.call('HINCRBY', stats(p), 'running', -1)
    redis.call('HINCRBY', stats(p), 'finishes', 1)
    redis.call('HINCRBYFLOAT', stats(p), 'elapsed', elapsed)
elseif not cancelling then
    return false
elseif status == 'queued' then
    redis.call('LREM',list(p),-1,id)
elseif status == 'scheduled' or status == 'retrying' then
    redis.call('ZREM',q..':delay',id)
elseif status ~= 'waiting' then
    return false
end

if cancelling or mode=='cancelled' then
    finish(id, p, 'cancelled')
    return 'cancelled'
end
if mode == 'completed' then
    if ARGV[10] and ARGV[10]~='' then redis.call('HSET', k, 'output_artifact', ARGV[10]) end
    redis.call('SET', KEYS[2], ARGV[4], 'EX', redis.call('HGET',k,'ttl'))
    if redis.call('SCARD',k..':children')>0 then
        redis.call('SET',k..':forward',ARGV[4])
        -- The parent result can expire before an agent resolves the children.
        if ARGV[10] and ARGV[10]~='' then
            redis.call('HSET',q..':forward_artifacts',id,ARGV[10])
        end
    end
    finish(id, p, 'completed')
    return 'completed'
end
if mode == 'yield' or mode == 'release' then
    if mode == 'yield' then
        redis.call('HSET', k, 'task', ARGV[4])
        event(id, 'yielded')
    end
    enqueue(id, p, mode == 'release')
    return 'queued'
end
local message, code = ARGV[5], ARGV[6]
local tries = tonumber(redis.call('HGET', k, 'retry_count'))
if ARGV[7] == '1' and tries < tonumber(redis.call('HGET',k,'max_retries')) then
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
        redis.call('ZADD', q..':delay', now+delay, id)
        redis.call('HSET', k, 'retry_at', now+delay)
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
    if status == 'completed' or status == 'failed' or status == 'cancelled' then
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
