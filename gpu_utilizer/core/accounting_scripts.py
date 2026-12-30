"""Lua fragments executed in the queue's existing compare-and-set operations."""

COMMON = """
local acct = q..':account:'
local function accounting()
    local raw = redis.call('HGET',acct..'settings','config')
    local config = raw and cjson.decode(raw)
    if config and config.enabled then return config end
end
-- UTC calendar buckets use Redis TIME, including leap years. Lua in Redis
-- does not expose os.date, and the API's clock must not reset a budget.
local function periods(at)
    local stamp = at or now
    local days = math.floor(stamp / 86400)
    local function jan(y)
        local n = y-1
        return (y-1970)*365+math.floor(n/4)-math.floor(n/100)+math.floor(n/400)-477
    end
    local y = 1970+math.floor(days/365.2425)
    if jan(y)>days then y=y-1 elseif jan(y+1)<=days then y=y+1 end
    local start = jan(y)
    local leap = jan(y+1)-start == 366
    for _,length in ipairs({31,leap and 29 or 28,31,30,31,30,31,31,30,31,30,31}) do
        if start+length>days then
            return {hour=math.floor(stamp/3600)*3600,day=days*86400,month=start*86400},
                   (start+length)*86400
        end
        start=start+length
    end
end
local buckets, next_month
local function balance(scope)
    local raw = redis.call('GET',acct..'balance:'..scope)
    local b = raw and cjson.decode(raw) or {queued=0,running=0,reserved_mb=0,
        reserved_seconds=0,reserved_cost=0,devices={},active_gpus=0}
    if not buckets then buckets,next_month = periods() end
    for period,start in pairs(buckets) do
        -- A backwards clock step must not clear an already-spent window.
        if not b[period] or b[period].start < start then
            b[period] = {start=start,seconds=0,cost=0}
        end
    end
    return b
end
local function save(scope,b)
    local key = acct..'balance:'..scope
    redis.call('SET',key,cjson.encode(b))
    if b.queued==0 and b.running==0 then redis.call('EXPIRE',key,32*86400) end
end
local defaults = {}
local function scopes(labels)
    local keys = {'cluster'}
    for _,kind in ipairs({'tenant','project','team','user'}) do
        local field = kind..'_id'
        local id = labels[field]
        -- Older checkpoints contain explicit JSON nulls. Normalize tenant
        -- first so a real project, team or user keeps its unscoped identity.
        if id==cjson.null then
            labels[field]=nil
        elseif id then
            local key = kind..':'..id
            local tenant = labels.tenant_id
            if tenant and kind~='tenant' then
                local scoped = 'scoped:'..kind..':'..string.len(tenant)..':'..tenant..':'..id
                defaults[scoped] = key
                key = scoped
            end
            keys[#keys+1]=key
        end
    end
    return keys
end
local function rule(scope)
    local raw = redis.call('HGET',acct..'settings','rule:'..scope)
    if not raw and defaults[scope] then
        raw = redis.call('HGET',acct..'settings','rule:'..defaults[scope])
    end
    return raw and cjson.decode(raw)
end
local function alert(scope,policy,field,reason,value,limit)
    local once = acct..'alert:'..cjson.encode({scope,field,reason})
    if redis.call('SET',once,1,'EX',60,'NX') then
        local data = cjson.encode({timestamp=now,scope=scope,field=field,policy=policy,
            reason=reason,value=value,limit=limit})
        redis.call('LPUSH',acct..'alerts',data)
        redis.call('LTRIM',acct..'alerts',0,99)
        redis.call('EXPIRE',acct..'alerts',86400*30)
        redis.call('PUBLISH',acct..'alerts',data)
    end
end
local function check(scope,r,field,value)
    local limit = r[field]
    if not limit then return false end
    if not value or value>limit then
        local reason = value and 'exceeded' or 'unknown'
        alert(scope,r.policy,field,reason,value,limit)
        return field..':'..reason
    elseif value>=limit*r.threshold then
        alert(scope,r.policy,field,'threshold',value,limit)
    end
    return false
end
"""

AGGREGATE = """
-- One sparse hash entry per combination of dimensions. No task, attempt or
-- dispatch IDs appear in aggregate keys. Raw events expire independently.
local function retain(key,days)
    -- Concurrent attempts can carry different retention policies. Never
    -- shorten a shared bucket or index below a previous writer's lifetime.
    local seconds=days*86400
    if redis.call('PTTL',key)<seconds*1000 then redis.call('EXPIRE',key,seconds) end
end
local function aggregate(labels,values,days,parts)
    if not buckets then buckets,next_month = periods() end
    local field = cjson.encode({labels.device_uuid or false,labels.server_id or false,
        labels.agent_id or false,labels.worker_id or false,labels.handler or false,labels.queue or false,
        labels.model or false,labels.version or false,labels.tenant_id or false,labels.user_id or false,
        labels.project_id or false,labels.team_id or false})
    local writes = {}
    local function collect(at,metrics)
        local periods_at = at and periods(at) or buckets
        for period,start in pairs(periods_at) do
            local key = acct..'usage:'..period..':'..start
            local row = writes[key]
            if not row then
                local raw = redis.call('HGET',key,field)
                row = raw and cjson.decode(raw) or {labels=labels,values={}}
                writes[key]=row
            end
            for name,value in pairs(metrics) do
                local old = row.values[name] or 0
                if string.sub(name,1,5)=='peak_' then row.values[name]=math.max(old,value)
                else row.values[name]=old+value end
            end
        end
    end
    if parts then
        for _,part in ipairs(parts) do collect(part.at, part.values) end
    else
        collect(nil,values)
    end
    -- Preflight all reads and encodes before writing a single bucket.
    for key,row in pairs(writes) do writes[key]=cjson.encode(row) end
    for key,value in pairs(writes) do
        redis.call('HSET',key,field,value)
        retain(key,days)
    end
end
local function request_repair(identity,days)
    redis.call('ZADD',acct..'repairs',now,identity)
    retain(acct..'repairs',days)
end
local function index_event(identity,at,days)
    local key = acct..'events:'..(math.floor(at/86400)*86400)
    redis.call('ZADD',key,at,identity)
    retain(key,days)
end
local function journal(id,attempt,dispatch,labels,values,days,parts)
    local identity = id..':'..(attempt or 'pending')..':'..(dispatch or '')
    local entry = cjson.encode({job_id=id,attempt_id=attempt,dispatch_id=dispatch,
        timestamp=string.format('%.6f',now),labels=labels,values=values,days=days,parts=parts})
    if redis.call('SET',acct..'event:'..identity,entry,'NX','EX',days*86400) then
        if not pcall(aggregate,labels,values,days,parts) then
            request_repair(identity,days)
        end
        -- The index and aggregate can fail independently. Repairing the index
        -- must never merge the metrics of an already counted attempt again.
        if not pcall(index_event,identity,now,days) then
            request_repair('index:'..identity,days)
        end
    end
end
"""

RECONCILE = (
    COMMON
    + AGGREGATE
    + """
local repaired,queue = 0,acct..'repairs'
local function retry(identity,raw,index)
    local row = cjson.decode(raw)
    now,buckets=tonumber(row.timestamp),nil
    if index then index_event(identity,now,row.days)
    else aggregate(row.labels,row.values,row.days,row.parts) end
end
local tail
for _,item in ipairs(redis.call('ZRANGE',queue,0,tonumber(ARGV[1])-1)) do
    local index = string.sub(item,1,6)=='index:'
    local identity = index and string.sub(item,7) or item
    local raw = redis.call('GET',acct..'event:'..identity)
    if not raw then redis.call('ZREM',queue,item)
    elseif pcall(retry,identity,raw,index) then
        redis.call('ZREM',queue,item)
        repaired=repaired+1
    else
        -- A persistently damaged bucket must not starve unrelated repairs.
        tail=tail or tonumber(redis.call('ZREVRANGE',queue,0,0,'WITHSCORES')[2])
        tail=tail+1
        redis.call('ZADD',queue,tail,item)
    end
end
return repaired
"""
)

PENDING = """
local function pending(labels,delta)
    for _,scope in ipairs(scopes(labels)) do
        local b = balance(scope)
        b.queued=math.max(0,b.queued+delta)
        save(scope,b)
    end
end
local function finish_pending(id,status,raw)
    local k = job(id)
    local record = cjson.decode(raw)
    pending(record.labels,-1)
    redis.call('HDEL',k,'account_pending')
    local values = {jobs=1, [status]=1}
    if status=='failed' then values.errors=1 end
    journal(id,nil,nil,record.labels,values,record.days)
end
"""

SUBMIT = """
local submission_config = accounting()
local function submit_budget(data)
    if not submission_config then return nil end
    local labels = {tenant_id=data.tenant_id,team_id=data.team_id,project_id=data.project_id,
        user_id=data.user_id,model=data.model,version=data.version,handler=data.handler,queue=data.queue}
    for _,scope in ipairs(scopes(labels)) do
        local r = rule(scope)
        if r and r.max_queued_jobs and check(scope,r,'max_queued_jobs',balance(scope).queued+1) then
            if r.policy=='hard_limit' or r.policy=='defer_until_reset' then return false end
            if r.policy=='downgrade_priority' then data.priority='4' end
        end
    end
    return labels
end
local function reserve_pending(k,labels)
    pending(labels,1)
    redis.call('HSET',k,'account_pending',
               cjson.encode({labels=labels,days=submission_config.retention_days}))
end
"""

DEVICE = """
-- Limit the work in any one Lua invocation, including malformed timestamps.
local max_hours = 31*24
local function edge_key(dev,at)
    return acct..'edge:'..dev..':'..at
end
-- A virtual meter advances by dt / sum(active weights), once per physical
-- device. Each holder multiplies its meter delta by its own weight on exit.
-- This integrates overlaps without scanning all holders on every heartbeat.
local function meter(dev,days)
    local raw = redis.call('GET',acct..'device:'..dev)
    if not raw then return {weight=0,count=0,seconds=0,cost=0,joules=0,unpriced=0,last=now,expiry=now} end
    local d = cjson.decode(raw)
    local start = tonumber(d.last)
    d.expiry=tonumber(d.expiry)
    if not d.expiry or type(d.weight)~='number' or type(d.count)~='number'
        or type(d.seconds)~='number' or type(d.cost)~='number'
        or type(d.joules)~='number' or type(d.unpriced)~='number' then
        error('Invalid device meter')
    end
    d.last=math.max(now,start)
    local left = max_hours
    while start<now and (start<d.expiry or d.count>0) do
        local edge = math.min(now,(math.floor(start/3600)+1)*3600)
        if left==0 then edge=now end
        local dt = math.max(0,math.min(edge,d.expiry)-start)
        local cost = (d.rate or 0)*dt/3600
        local energy = (d.power or 0)*dt
        if d.count>0 and d.weight>0 then
            d.seconds=d.seconds+dt/d.weight
            d.cost=d.cost+cost/d.weight
            d.joules=d.joules+energy/d.weight
            if not d.rate then d.unpriced=d.unpriced+dt/d.weight end
            -- One shared reading per UTC boundary, regardless of parallel jobs.
            if edge%3600==0 then
                redis.call('SET',edge_key(dev,edge),cjson.encode({seconds=d.seconds,
                    cost=d.cost,joules=d.joules,unpriced=d.unpriced}),'EX',days*86400)
            end
        else
            local idle={device_seconds=dt, rental_cost_usd=cost, unallocated_cost_usd=cost,
                idle_cost_usd=d.warmup and 0 or cost, warmup_cost_usd=d.warmup and cost or 0,
                estimated_energy_joules=energy, unpriced_seconds=d.rate and 0 or dt,
                [d.warmup and 'warmup_seconds' or 'idle_seconds']=dt}
            local part = math.floor(start/3600)~=math.floor(now/3600) and {{at=start,values=idle}} or nil
            local labels={device_uuid=dev,agent_id=d.agent,server_id=d.server}
            -- A claim may have already removed the job from the pending list.
            -- Preserve just the failed interval without aborting that claim.
            if not pcall(aggregate,labels,idle,days,part) then
                local identity='meter:'..redis.call('INCR',acct..'meter_sequence')
                local entry=cjson.encode({timestamp=math.floor(start),labels=labels,
                    values=idle,days=days})
                redis.call('SET',acct..'event:'..identity,entry,'EX',days*86400)
                request_repair(identity,days)
            end
        end
        start=edge
        left=left-1
    end
    return d
end
local function store_meter(dev,d,days)
    local key = acct..'device:'..dev
    -- Redis cjson rounds epoch seconds to 14 significant digits. Preserve
    -- Redis TIME's microseconds on both sides of each accounting boundary.
    d.last=string.format('%.6f',d.last)
    d.expiry=string.format('%.6f',d.expiry)
    redis.call('SET',key,cjson.encode(d))
    if d.count==0 then redis.call('EXPIRE',key,days*86400) end
end
"""

HEARTBEAT = (
    COMMON
    + AGGREGATE
    + DEVICE
    + """
if ARGV[4]~='' and redis.call('GET',ARGV[4])~=ARGV[5] then return 0 end
if ARGV[6]~='' and redis.call('GET',ARGV[6])~=ARGV[7] then return 0 end
local config = accounting()
if not config then return -1 end
local a = cjson.decode(ARGV[1])
local d = meter(a.device_uuid,config.retention_days)
d.rate,d.power,d.server,d.agent = a.hourly_rate,a.power_watts,a.server_id,a.agent_id
d.expiry,d.warmup,d.heartbeat=now+tonumber(ARGV[2]),ARGV[3]=='1',true
store_meter(a.device_uuid,d,config.retention_days)
return 1
"""
)

CLAIM = """
local function admission(k,id,p,worker,placement,config,queued,dispatch)
    if not config then
        if redis.call('LREM',list(p),-1,id)~=1 then return false end
        if queued then
            pending(cjson.decode(queued).labels,-1)
            redis.call('HDEL',k,'account_pending')
        end
        return true
    end
    local valid,t = pcall(cjson.decode,redis.call('HGET',k,'task'))
    if not valid or type(t)~='table' then t={} end
    local labels = {tenant_id=t.tenant_id,team_id=t.team_id,project_id=t.project_id,user_id=t.user_id,
        handler=redis.call('HGET',k,'handler'),model=t.model,version=t.version or 'latest',queue=t.queue or 'default'}
    local a = cjson.decode(placement)
    local dev = a.device_uuid
    local all = scopes(labels)
    local rules, balances = {}, {}
    local cold = 0
    for _,scope in ipairs(all) do
        local r = rule(scope)
        if r then
            rules[scope]=r
            cold=math.max(cold,r.cold_start_seconds or 0)
        end
    end
    -- Claims are independent. If the rest of the batch is refused, its first
    -- member still needs the entire model and may pay for the whole forward.
    local width = a.planned_width or 1
    local memory = a.reserved_mb or ((t.memory_estimate or 1024)+(t.model_memory_mb or 0))
    local fixed, duration = 0, nil
    if width>1 then
        fixed=a.fixed_mb or memory*width
        memory=math.max(0,memory-math.ceil(fixed/width))
        duration=a.estimated_batch_seconds or (a.estimated_seconds and a.estimated_seconds*width)
    elseif a.fixed_mb then
        memory=math.max(memory,a.fixed_mb)
    end
    local seconds = duration or a.estimated_seconds or a.estimated_batch_seconds
    local fallback = not seconds and cold>0
    if fallback then seconds=cold end
    local cost = dev and seconds and a.hourly_rate and seconds*a.hourly_rate/3600
    local shared = fixed>0 or duration~=nil
    local ledger=acct..'holders:'..dispatch
    local first = {}
    local downgrade,delay,warning
    for _,scope in ipairs(all) do
        local b = balance(scope)
        balances[scope]=b
        if shared then first[scope]=redis.call('HEXISTS',ledger,scope)==0 end
        local r = rules[scope]
        if r then
            local add_seconds,add_cost=seconds,cost
            if duration and not first[scope] then
                add_seconds=0
                if cost then add_cost=0 end
            end
            local function test(name,value,reset,period)
                -- The previous period has already closed. Never borrow the
                -- next balance when a Redis failover moves TIME backwards.
                if period and b[period].start>buckets[period] then value=nil end
                local reason = check(scope,r,name,value)
                if reason then
                    warning=reason
                    if r.policy=='hard_limit' then
                        redis.call('HSET',k,'budget_reason',reason)
                        return true
                    elseif r.policy=='defer_until_reset' then
                        delay=math.max(delay or 0, (value and reset) or now+1)
                    elseif r.policy=='downgrade_priority' then downgrade=true end
                end
            end
            if test('max_concurrent_jobs',b.running+1)
            or test('max_reserved_mb',b.reserved_mb+memory+(first[scope] and fixed or 0))
            or test('max_active_gpus',dev and b.active_gpus+(b.devices[dev] and 0 or 1))
            or test('max_cost_per_job',cost and cost+tonumber(redis.call('HGET',k,'spent_usd') or 0))
            or test('gpu_seconds_per_hour',add_seconds and b.hour.seconds+b.reserved_seconds+add_seconds,buckets.hour+3600,'hour')
            or test('gpu_seconds_per_day',add_seconds and b.day.seconds+b.reserved_seconds+add_seconds,buckets.day+86400,'day')
            or test('gpu_seconds_per_month',add_seconds and b.month.seconds+b.reserved_seconds+add_seconds,next_month,'month')
            or test('daily_spend',add_cost and b.day.cost+b.reserved_cost+add_cost,buckets.day+86400,'day')
            or test('monthly_spend',add_cost and b.month.cost+b.reserved_cost+add_cost,next_month,'month')
            then return false end
        end
    end
    if warning then redis.call('HSET',k,'budget_reason',warning)
    else redis.call('HDEL',k,'budget_reason') end
    if delay or (downgrade and p~='4') then
        if not delay then
            -- Leave the source untouched until the destination has room.
            local cap=tonumber(redis.call('HGET',k,'capacity'))
            local slots=redis.call('HMGET',stats(4),'outstanding','scheduled')
            if cap and tonumber(slots[1] or 0)-tonumber(slots[2] or 0)>=cap then return false end
        end
        if redis.call('LREM',list(p),-1,id)~=1 then return false end
        if delay then
            -- Return the job to the scheduler for deadline expiry even when
            -- the next budget window starts much later.
            local deadline=tonumber(redis.call('HGET',k,'deadline'))
            if deadline then delay=math.min(delay,deadline) end
            defer_retry(id,delay)
            event(id,'scheduled')
            notify()
        else
            redis.call('HINCRBY',stats(p),'outstanding',-1)
            redis.call('HINCRBY',stats(4),'outstanding',1)
            redis.call('HSET',k,'priority',4)
            enqueue(id,'4',false)
        end
        return false
    end
    local weight,profile = 1,nil
    local policy = config.cost_allocation
    if policy=='proportional_to_items' then weight=t.batch_size or 1
    elseif policy=='proportional_to_estimated_compute' then weight=seconds
    elseif policy=='proportional_to_measured_resources' then
        profile=acct..'measured:'..cjson.encode({labels.handler,labels.model,labels.version,
            t.batch_size or 1,dev or false,(t.tags and t.tags.precision) or ''})
        weight=a.measured_resources or tonumber(redis.call('GET',profile) or 0)
    end
    local record = {labels=labels, days=config.retention_days, start=string.format('%.6f',now), seconds=seconds or 0, cost=cost or 0,
        memory=memory, estimated=cost~=nil, worker=worker, device=dev, agent=a.agent_id,
        server=a.server_id,profile=profile, fixed=fixed, batch_seconds=duration,cold=fallback}
    if not weight or weight<=0 then weight=t.batch_size or 1 record.fallback=true end
    -- Lua errors do not roll back prior Redis writes. Read the meter before
    -- removing the job so a damaged device cannot strand it without a lease.
    local d
    if dev then
        local ok,reading=pcall(meter,dev,record.days)
        if not ok then
            redis.call('HSET',k,'budget_reason','device_meter:unavailable')
            return false
        end
        d=reading
    end
    if redis.call('LREM',list(p),-1,id)~=1 then
        if d then store_meter(dev,d,record.days) end
        return false
    end
    if d then
        if d.expiry<=now then d.heartbeat=false end
        if not d.heartbeat then d.expiry=now+tonumber(ARGV[4]) end
        d.server,d.agent,d.rate,d.power = a.server_id,a.agent_id,a.hourly_rate,a.power_watts
        d.weight,d.count = d.weight+weight,d.count+1
        record.meter = {weight=weight,seconds=d.seconds,cost=d.cost,joules=d.joules,unpriced=d.unpriced}
        store_meter(dev,d,record.days)
    end
    for scope,b in pairs(balances) do
        if queued then b.queued=math.max(0,b.queued-1) end
        b.running=b.running+1
        if shared then redis.call('HINCRBY',ledger,scope,1) end
        b.reserved_mb=b.reserved_mb+memory+(first[scope] and fixed or 0)
        if not duration or first[scope] then
            b.reserved_seconds=b.reserved_seconds+record.seconds
            b.reserved_cost=b.reserved_cost+record.cost
        end
        if dev then
            if not b.devices[dev] then b.active_gpus=b.active_gpus+1 end
            b.devices[dev]=(b.devices[dev] or 0)+1
        end
        save(scope,b)
    end
    redis.call('HDEL',k,'account_pending')
    redis.call('HSET',k,'reservation',cjson.encode(record))
    redis.call('HINCRBY',acct..'dispatch',dispatch,1)
    return true
end
"""

SETTLE = """
local function share(v,d,m,weight,mode)
    v.device_seconds=math.max(0,d.seconds-m.seconds)*weight
    v.rental_cost_usd=math.max(0,d.cost-m.cost)*weight
    v.estimated_energy_joules=math.max(0,d.joules-m.joules)*weight
    v.unpriced_seconds=math.max(0,d.unpriced-m.unpriced)*weight
    if mode=='release' then v.unallocated_cost_usd=v.rental_cost_usd
    else v.allocated_cost_usd=v.rental_cost_usd end
end
-- Exact meter shares follow changes in tariff and concurrency. The worker
-- reports one duration for the whole attempt, so prorate those measurements.
-- Discrete outcomes and peaks belong to the completion bucket only.
local function split(r,v,mode,reading)
    r.start=tonumber(r.start)
    if not r.start or now<=r.start then return end
    local first,last=math.floor(r.start/3600),math.floor(now/3600)
    if first==last then return end
    if last-first>max_hours then v.utc_split_incomplete=1 return end
    local continuous={allocation_seconds=true,vram_mb_seconds=true,gpu_seconds=true,
        cpu_seconds=true,cpu_prepare_seconds=true,cpu_finalize_seconds=true,
        transfer_seconds=true,model_load_seconds=true,energy_joules=true,
        budget_gpu_seconds=true,estimated_cost_usd=true}
    local parts, prior = {}, r.meter
    for hour=first,last do
        local metrics={}
        local start,edge=hour*3600,(hour+1)*3600
        local portion=(math.min(now,edge)-math.max(start,r.start))/(now-r.start)
        if r.device then
            local sample=reading
            if hour<last then
                local raw=redis.call('GET',edge_key(r.device,edge))
                if not raw then v.utc_split_incomplete=1 return end
                sample=cjson.decode(raw)
            end
            share(metrics,sample,prior,r.meter.weight,mode)
            prior=sample
            if not v.gpu_seconds and mode~='release' then
                metrics.budget_gpu_seconds=metrics.device_seconds
            end
        end
        for field,value in pairs(v) do
            if not metrics[field] then
                if continuous[field] then metrics[field]=value*portion
                elseif hour==last then metrics[field]=value end
            end
        end
        parts[#parts+1]={at=start,values=metrics}
    end
    return parts
end
local function settle(id,k,mode,dispatch,last,elapsed,raw,reserved)
    local r = cjson.decode(reserved)
    local n = tonumber(redis.call('HGET',acct..'dispatch',dispatch) or 1)
    local v = {allocation_seconds=elapsed,queue_seconds=tonumber(redis.call('HGET',k,'queue_time') or 0),
        batches=1/n,attempts=1, estimated_cost_usd=r.batch_seconds and r.cost/n or r.cost}
    if not r.estimated then v.unestimated_attempts=1 end
    if r.cold then v.cold_start_estimates=1 end
    if r.fallback then v.weight_fallbacks=1 end
    local retry = ARGV[7]=='1' and tonumber(redis.call('HGET',k,'retry_count')) <
        tonumber(redis.call('HGET',k,'max_retries'))
    local again = mode=='release' or mode=='yield' or retry
    if mode=='release' then v.released=1
    elseif mode=='yield' then v.yielded=1
    elseif mode=='completed' then v.completed=1
    elseif mode=='cancelled' or mode=='cancel' then v.cancelled=1
    else
        v.errors=1
        if retry then v.retries=1 else v.failed=1 end
        if mode=='reap' then v.expired=1 end
    end
    if not again then v.jobs=1 end
    local measurement = cjson.decode(raw and raw~='' and raw or '{}')
    -- A sibling may have expired or been cancelled between claim and launch.
    -- Only measured work follows the actual batch width. The original dispatch
    -- still owns the reservation, forecast and single batch count.
    local width = math.min(n,measurement.executed_width or n)
    measurement.executed_width=nil
    for name,value in pairs(measurement) do
        if string.sub(name,1,5)=='peak_' then v[name]=value
        else v[name]=value/width end
    end
    if v.peak_vram_mb then v.vram_mb_seconds=v.peak_vram_mb*elapsed/width end
    if r.profile and v.gpu_seconds and v.peak_vram_mb and v.gpu_seconds*v.peak_vram_mb>0 then
        redis.call('SET',r.profile,v.gpu_seconds*v.peak_vram_mb,'EX',r.days*86400)
    end
    local dev = r.device
    local reading
    if dev then
        local d = meter(dev,r.days)
        local m = r.meter
        share(v,d,m,m.weight,mode)
        reading={seconds=d.seconds,cost=d.cost,joules=d.joules,unpriced=d.unpriced}
        d.count=d.count-1
        d.weight=d.weight-m.weight
        if d.count==0 then
            d.weight,d.seconds,d.cost,d.joules,d.unpriced=0,0,0,0,0
            if not d.heartbeat then d.expiry=now end
        end
        store_meter(dev,d,r.days)
    else
        v.unknown_device_attempts=1
    end
    local cost = v.allocated_cost_usd or 0
    local seconds = v.gpu_seconds or v.device_seconds or elapsed/n
    if mode=='release' then seconds=0 end
    if not v.gpu_seconds then v.unmeasured_attempts=1 end
    v.budget_gpu_seconds=seconds
    local parts=split(r,v,mode,reading)
    local current={}
    if parts then
        if not buckets then buckets,next_month=periods() end
        for name,start in pairs(buckets) do
            local charge={seconds=0,cost=0}
            current[name]=charge
            for _,part in ipairs(parts) do
                if part.at>=start then
                    charge.seconds=charge.seconds+part.values.budget_gpu_seconds
                    charge.cost=charge.cost+(part.values.allocated_cost_usd or 0)
                end
            end
        end
    end
    if cost>0 then redis.call('HINCRBYFLOAT',k,'spent_usd',cost) end
    for _,scope in ipairs(scopes(r.labels)) do
        local b = balance(scope)
        b.running=math.max(0,b.running-1)
        local fixed = r.fixed or 0
        local release = true
        if fixed>0 or r.batch_seconds then
            local ledger=acct..'holders:'..dispatch
            release=redis.call('HINCRBY',ledger,scope,-1)<=0
            if release then redis.call('HDEL',ledger,scope) end
        end
        b.reserved_mb=math.max(0,b.reserved_mb-r.memory-(release and fixed or 0))
        if not r.batch_seconds or release then
            b.reserved_seconds=math.max(0,b.reserved_seconds-r.seconds)
            b.reserved_cost=math.max(0,b.reserved_cost-r.cost)
        end
        if b.running==0 then b.reserved_mb,b.reserved_seconds,b.reserved_cost=0,0,0 end
        if dev and b.devices[dev] then
            b.devices[dev]=b.devices[dev]-1
            if b.devices[dev]<=0 then b.devices[dev]=nil b.active_gpus=b.active_gpus-1 end
        end
        if again then b.queued=b.queued+1 end
        local policy = rule(scope)
        if policy and policy.max_cost_per_job then
            check(scope,policy,'max_cost_per_job',tonumber(redis.call('HGET',k,'spent_usd') or 0))
        end
        for _,name in ipairs({'hour','day','month'}) do
            b[name].cost=b[name].cost+(parts and current[name].cost or cost)
            b[name].seconds=b[name].seconds+(parts and current[name].seconds or seconds)
            if policy then
                check(scope,policy,'gpu_seconds_per_'..name,b[name].seconds)
                if name~='hour' then check(scope,policy,name=='day' and 'daily_spend' or 'monthly_spend',b[name].cost) end
            end
        end
        save(scope,b)
    end
    if again then redis.call('HSET',k,'account_pending',cjson.encode({labels=r.labels,days=r.days})) end
    if last then redis.call('HDEL',acct..'dispatch',dispatch) end
    redis.call('HDEL',k,'reservation')
    r.labels.device_uuid,r.labels.agent_id,r.labels.server_id,r.labels.worker_id=dev,r.agent,r.server,r.worker
    journal(id,redis.call('HGET',k,'attempt'),dispatch,r.labels,v,r.days,parts)
end
"""
