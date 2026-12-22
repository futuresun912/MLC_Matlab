function rule = occ_v4_rule(S,Y,prior,force,rule,aux,ensemble,v5,precisionGuard,nodeMargin)
% Search only training validation scores. Bucket each label-instance score
% once for a prior exponent, then use cumulative counts at all cutoffs.
if nargin<8, v5=false; end
if nargin<9, precisionGuard=true; end
if nargin<10, nodeMargin=false; end
[L,n] = size(Y);
ratio = max(.04,min(4,prior/max(eps,mean(prior))));
positive = sum(Y,2);
cardinality = sum(Y,1)';
total = max(1,sum(positive));
active = find(prior>0);
best = -Inf;
rules = [0 0];
if ~isempty(aux)
    rules = [rules; .7 0; .55 1; .8 .75];
end
cuts = [.09 .12 .15 .17 .19 .21 .23 .25 .27 .30 .33 .36 .40 .45 .5];
powers = [0 .18 .32 .45 .55];
% Thin positive support makes errors per positive sensitive to a few
% extra false positives. Calibrate rare-label F1 under a soft error cap.
wide = v5 && L>=64 && n>=100 && sum(prior)>=2;
rare = wide && mean(prior)<1/80;
if rare
    powers = [.28 .35 .42 .5];
    cuts = [.15 .16 .17 .18 .19 .20 .21 .22 .23 .24 .25 .27 .30 .34];
    if ~isempty(aux), rules = [rules; .8 1]; end
elseif wide && ensemble && precisionGuard
    cuts = [.17 .2 .23 .25 .27 .29 .30 .31 .32 .33 .35 .38 .42 .46 .5];
    powers = [0 .12 .21 .32 .42];
    if ~isempty(aux), rules = [rules; .8 .3]; end
end
if nodeMargin
    cuts = [.40 .45 .50];
    powers = [.08 0];
end
K = numel(cuts);
for r=1:size(rules,1)
    w = rules(r,1);
    h = rules(r,2);
    Z = S;
    if w>0
        Z = (1-w)*S + w*(aux{1}+h*(aux{2}-aux{1}));
    end
    Z(prior==0,:) = -Inf;
    Z(prior==1,:) = Inf;
    if force
        [~,idx] = max(Z(active,:),[],1);
        label = reshape(active(idx),[],1);
        hit = reshape(double(Y(label+(0:n-1)'*L)),[],1);
    end
    for e=powers
        mult = ratio.^e;
        id = find(Z>=cuts(1)*mult);
        id = id(:);
        [row,col] = ind2sub([L,n],id);
        truth = reshape(double(Y(id)),[],1);
        values = reshape(Z(id),[],1)./mult(row);
        bin = ones(size(values));
        for j=2:K, bin = bin+double(values>=cuts(j)); end
        T = counts(row,bin,truth,L,K);
        D = counts(row,bin,ones(size(bin)),L,K);
        err = counts(col,bin,1-2*truth,n,K)+cardinality;
        if force
            missing = accumarray(col,bin,[n,1],@max,0);
            fill = missing<K;
            dc = double(missing<(1:K));
            N = accumarray([label(fill),missing(fill)+1],1,[L,K]);
            P = accumarray([label(fill),missing(fill)+1],hit(fill),[L,K]);
            Tf = T+cumsum(P,2);
            Df = D+cumsum(N,2);
            Ef = err+dc.*(1-2*hit);
        end
        for fillTop=double(force):-1:0
            if fillTop
                tp=Tf; den=Df+positive; exact=mean(Ef==0,1);
            else
                tp=T; den=D+positive; exact=mean(err==0,1);
            end
            risk = (sum(den,1)-2*sum(tp,1))/total;
            macro = mean(2*tp./max(1,den),1);
            micro = 2*sum(tp,1)./max(1,sum(den,1));
            if rare
                budget = 1.23-.18*double(ensemble);
                score = 2*exact+4*macro+micro-.15*risk-2.5*max(0,risk-budget);
            elseif wide && ensemble && precisionGuard
                score = 1.7*exact+macro+micro-2.6*risk;
            elseif ensemble
                % Give the smoothed predictor a stronger precision guard.
                score = 2*exact+1.5*macro+micro-1.15*risk-1.25*max(0,risk-1);
            else
                score = 2*exact+1.8*macro+micro-.35*risk-.75*max(0,risk-1.13);
            end
            [quality,k] = max(score);
            if quality>best
                rule.threshold=cuts(k);
                rule.exponent=e;
                rule.mix=w;
                rule.local=h;
                rule.allowEmpty=~fillTop;
                best=quality;
            end
        end
    end
end
rule.validationObjective=best;
if v5
    rule.rare = rare;
    rule.wide = wide;
end
end

function C = counts(row,bin,value,n,k)
C = accumarray([row bin],value,[n k]);
C = fliplr(cumsum(fliplr(C),2));
end
