function cal = mlsf_rule_v5(m,a,b,Y)
% Score the V3 grid from cumulative counts. Keep proposal order, tie
% handling, and the optional follow-up search over recurring label sets.
if numel(Y)<4096 && ~(isfield(m.options,'v7') && m.options.v7)
    cal = mlsf_rule_v3(m,a,b,Y);
    return
end
Y = logical(Y);
[L,n] = size(Y);
pos = sum(Y,2);
card = sum(Y,1)';
total = sum(pos);
ratio = max(.04,min(4,m.prior/max(eps,mean(m.prior))));
cuts = [.05 .075 .10 .135 .17 .21 .26 .28 .32 .4 .5];
priority = [10 11 9 8 7 6 5 4 3 2 1];
K = numel(cuts);
best = -Inf;
for mix=[.35 0 .75 1]
    S = a+mix*(b-a);
    if m.nonempty
        active = find(m.prior>0);
        [~,j] = max(S(active,:),[],1);
        label = reshape(active(j),[],1);
        hit = double(reshape(Y(label+L*(0:n-1)'),[],1));
    end
    S(m.prior==0,:) = -Inf;
    S(m.prior==1,:) = Inf;
    for e=[0 .18 .32]
        scale = ratio.^e;
        idx = find(S>=cuts(1)*scale);
        idx = idx(:);
        [row,col] = ind2sub([L n],idx);
        s = reshape(S(idx),[],1);
        y = double(reshape(Y(idx),[],1));
        mult = reshape(scale(row),[],1);
        % Compare against the multiplied cut, exactly as in mlsf_decide.
        % Dividing the score would change ties on a threshold.
        bin = ones(size(s));
        for k=2:K, bin = bin+(s>=cuts(k)*mult); end
        tp = above(row,bin,y,L,K);
        count = above(row,bin,ones(size(y)),L,K);
        errors = above(col,bin,1-2*y,n,K)+card;
        den = pos+count;
        if m.nonempty
            % If no label is predicted, the fallback adds one bit at
            % every threshold above this example's largest occupied bin.
            last = accumarray(col,bin,[n,1],@max,0);
            fill = last<K;
            add = [label(fill) last(fill)+1];
            tp1 = tp+cumsum(accumarray(add,hit(fill),[L K]),2);
            den1 = den+cumsum(accumarray(add,ones(nnz(fill),1),[L K]),2);
            err1 = errors+(last<(1:K)).*(1-2*hit);
            scores = objective(tp1,den1,err1,total,L*n);
            allow = objective(tp,den,errors,total,L*n);
            allow(sum(err1,1)<=total) = -Inf;
            scores = [scores;allow];
        else
            scores = objective(tp,den,errors,total,L*n);
        end
        scores = scores(:,priority);
        [value,k] = max(scores(:));
        if value>best
            [i,j] = ind2sub(size(scores),k);
            cal = struct('threshold',cuts(priority(j)),'exponent',e,'mix',mix, ...
                'validationRows',n,'bonus',0,'allowEmpty',i==2);
            best = value;
        end
    end
end
if ~isempty(m.support)
    S = a+cal.mix*(b-a);
    for bonus=[.025 .06 .12 .24]
        c = cal;
        c.bonus = bonus;
        P = mlsf_decide(m,S,c);
        value = objective(sum(P & Y,2),pos+sum(P,2),sum(P~=Y,1)',total,L*n);
        if value>best, best=value; cal=c; end
    end
end
end

function v = above(idx,bin,w,n,K)
counts = accumarray([idx(:) bin],w,[n K]);
v = fliplr(cumsum(fliplr(counts),2));
end

function value = objective(tp,den,errors,total,N)
err = sum(errors,1);
value = mean(errors==0,1) - err/N + ...
    mean(2*tp./max(1,den),1) + 2*sum(tp,1)./max(1,sum(den,1)) - ...
    1.5*max(0,err/max(1,total)-1.04) - .75*max(0,err/max(1,total)-.7);
end
