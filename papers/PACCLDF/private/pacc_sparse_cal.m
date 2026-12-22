function cal = pacc_sparse_cal(channels,Y,m)
% Select a single decision rule for all metrics within the training fold.
weights = [.15 .75 .10; .35 .45 .20; .65 .30 .05; .10 .35 .55; 1 0 0];
if isfield(m.local,'stumps'), weights = [.1 .9 0; weights]; end
if isfield(m.local,'prototype')
    weights=[.1 .05 .85; .15 .85 0; weights];
end
best = -Inf;
Y = logical(Y);
target = sum(Y,1);
for i=1:size(weights,1)
    c = struct('weights',weights(i,:),'threshold',.4,'exponent',0, ...
        'validationRows',size(Y,1),'setBonus',0,'one',false);
    score = c.weights(1)*channels{1}+c.weights(2)*channels{2}+c.weights(3)*channels{3};
    [~,top] = max(score,[],2);
    idx = sub2ind(size(score),(1:size(Y,1))',top);
    if mean(sum(Y,2)==1)>.2
        p = false(size(Y)); p(idx) = true;
        value = quality(p,Y,target);
        if value>best, cal=c; cal.one=true; best=value; end
    end
    for power=[0 .16 .32]
        c.exponent = power;
        ratio = max(.04,min(4,m.prior/max(eps,mean(m.prior)))).^power;
        for t=[.4 .5 .32 .26 .21 .17 .135 .105 .08 .06 .04]
            pred = score>=t*ratio;
            if m.nonempty, pred(idx(~any(pred,2)))=true; end
            value = quality(pred,Y,target);
            if value>best, cal=c; cal.threshold=t; best=value; end
        end
    end
end
if numel(channels)>=4 && mean(sum(Y,2)==1)>.2
    % Evaluate an exactly-one constraint only as a candidate. Resolve
    % small validation ties in favour of the joint likelihood.
    c = cal;
    c.region = true;
    c.one = true;
    p = pacc_decode(channels,c,m);
    if quality(p,Y,target)>=best, cal=c; end
end
if cal.one, return; end
base=cal;
best=-Inf;
for bonus=[0 .015 .03 .06 .10]
    for scale=[1 1.25 1.5]
        c=base; c.setBonus=bonus; c.threshold=base.threshold*scale;
        p=pacc_decode(channels,c,m);
        value=quality(p,Y,target)+mean(all(p==Y,2));
        if value>best, cal=c; best=value; end
    end
end
if isfield(m,'lift') && ~isempty(m.lift)
    % One challenger on the same validation split. Require improvement
    % in both Exact-Match and the original weighted objective.
    c = cal;
    c.setLift = true;
    c.setBonus = max(.06,c.setBonus);
    p = pacc_decode(channels,c,m);
    exact = mean(all(p==Y,2));
    if exact>mean(all(pacc_decode(channels,cal,m)==Y,2)) && ...
            quality(p,Y,target)+exact>best
        cal = c;
    end
end
end

function s = quality(p,y,target)
both = p & y;
per = sum(both,1);
den = target+sum(p,1);
union = sum(p|y,2);
s = mean(all(p==y,2)) + mean((sum(both,2)+(union==0))./max(1,union)) + ...
    mean(2*per./max(1,den)) + 2*sum(per)/max(1,sum(den));
end
