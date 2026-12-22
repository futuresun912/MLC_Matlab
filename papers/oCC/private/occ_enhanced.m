function m = occ_enhanced(X,Y,o,ensemble)
% OCC_ENHANCED Single-chain holdout or out-of-bag ensemble calibration.
% X and Y have one row per example. Row sampling and ordering share the
% caller's temporary random stream. Landmark selection consumes no draws.
[n,d] = size(X);
L = size(Y,2);
if ~isfield(o,'v13'), o.v13=false; end
% In a wide binary panel, repeated row gathers of a dense response
% can dominate out-of-bag training. Keep one sparse training view.
compactY = o.v13 && L>=128 && nnz(Y)<.08*numel(Y) && nnz(X)==nnz(X==1);
if compactY, Y=sparse(Y); end
m.dimension = d;
m.labels = L;
m.options = o;
% This is private fit context, never an input flag or a stored option.
o.subspaceEnsemble = ensemble;
m.ensemble = ensemble;
m.enhanced = true;
m.chains = cell(1,1);
% With mostly singleton responses and sparse binary inputs, a fixed
% margin blend avoids estimating many thresholds on a tiny holdout.
compact = o.v4 && o.shared && o.calibrate && n>=30 && d>=n && ...
    nnz(X)<=.02*numel(X) && nnz(X)==nnz(X==1) && nnz(Y)<=1.5*n && all(any(Y,2));
tune = o.calibrate && n>=30 && ~compact;
val = [];
S = [];
sets = [];
support = [];
if ~ensemble
    if tune
        draw = randperm(n);
        cut = round(n*.2);
        val = draw(1:cut);
        fit = draw(cut+1:end);
        q = estimate(X(fit,:),Y(fit,:),o,1:d);
        S = occ_response(q,X(val,:),o.ridgeThreshold);
        prior = full(mean(Y(fit,:),1))';
        force = all(any(Y(fit,:),2));
        % Binary calibration consults templates only for L <= 256.
        if ~o.v10 || L<=256 || nnz(X)~=nnz(X==1)
            [sets,support] = occ_templates(full(Y(fit,:)));
        end
        rng(o.seed,'twister');
    end
    m.chains{1} = estimate(X,Y,o,1:d);
else
    D = max(1,round(o.per_F*d));
    N = max(1,round(o.per_N*n));
    m.chains = cell(1,o.m);
    % Bound calibration memory and amortize validation with OOB scores.
    nv = min(n,2048);
    if o.v4, nv = min(nv,max(6,round(.2*n))); end
    ids = round(linspace(1,n,nv));
    S = zeros(L,nv);
    count = zeros(1,nv);
    if o.v6, mass = zeros(L,nv); end
    prevalence = zeros(L,nv);
    paired = o.v12 && nnz(X)==nnz(X==1);
    for i=1:o.m
        if paired
            % Opposing ends of one random permutation minimize overlap
            % while preserving the marginal law of each sampled subspace.
            if mod(i,2)
                permutation = randperm(d);
                columns = permutation(1:D);
            else
                columns = permutation(end:-1:end-D+1);
            end
        else
            columns = randperm(d,D);
        end
        rows = randperm(n,N);
        q = estimate(X(rows,columns),Y(rows,:),o,columns);
        m.chains{i} = q;
        if tune && N<n
            if o.v10 && n<=2^22
                inBag = false(1,n);
                inBag(rows) = true;
                ok = ~inBag(ids);
            else
                ok = ~ismember(ids,rows);
            end
            if any(ok)
                score = occ_response(q,X(ids(ok),:),o.ridgeThreshold);
                if o.v6
                    mass(:,ok) = mass(:,ok)+q.weight;
                    score = score.*q.weight;
                end
                S(:,ok) = S(:,ok)+score;
                prevalence(:,ok) = prevalence(:,ok)+q.prior;
                count(ok) = count(ok)+1;
            end
        end
    end
    use = count>0;
    if nnz(use)>=6
        val = ids(use);
        if o.v6
            S = S(:,use)./mass(:,use);
        else
            S = S(:,use)./count(use);
        end
        prior = mean(prevalence(:,use)./count(use),2);
        force = all(any(Y,2));
        if o.v4
            fit = true(1,n);
            fit(val) = false;
            force = all(any(Y(fit,:),2));
        end
    end
end
if compactY
    % Use dense labels again for holdout decoding and calibration.
    Y=full(Y);
end
rule = struct('bonus',0,'threshold',o.ridgeThreshold,'exponent',0,'validationRows',numel(val));
if compact
    m.margin = occ_margin(X,Y,o);
    rule.margin = .70;
    rule.marginConverged = all(m.margin.converged);
    rule.threshold = .40;
    rule.exponent = .08;
elseif o.v4 && ~isempty(val) && nnz(X)==nnz(X==1)
    % The auxiliary fit never sees a validation target. OOB chain scores
    % use only members which omitted that row.
    shared = o.shared && min(n,d)<=3200;
    if shared
        z = occ_shared_fit(X(fit,:),Y(fit,:),o.v5);
        [A,B] = occ_shared_predict(z,X(val,:));
        aux = {A,B};
        clear z A B
    else
        aux = {};
    end
    % Each validation row sees far fewer than m votes. Approximate the
    % lower score variance of a full ensemble by shrinking toward the
    % calibration prior. All inputs to this heuristic are training-only.
    relaxOOB = o.v6 && ensemble && sum(prior)>=2 && L>=64;
    if relaxOOB
        relax = sqrt(.5+.5*count(use)/o.m);
        S = prior+(S-prior).*relax;
    end
    nodeMargin=o.v6 && o.nodeMargin && sum(prior)<=1.5 && nnz(X)<=.025*numel(X) && all(any(Y(fit,:),2));
    rule = occ_v4_rule(S,logical(Y(val,:)'),prior,force,rule,aux,ensemble,o.v5,o.precisionGuard,nodeMargin);
    if o.v6
        rule.adjustedOOB = relaxOOB;
        rule.nodeMarginGrid = nodeMargin;
    end
    if rule.mix>0
        m.shared = occ_shared_fit(X,Y,o.v5);
        if rule.local==0
            % A purely linear blend needs no reference examples at inference.
            m.shared = rmfield(m.shared,{'reference','labels','sets'});
        end
    end
elseif ~isempty(val)
    rule = tune_rule(S,logical(Y(val,:)'),prior,force,rule,sets,support,o.v4);
end
if o.v8 && ~isempty(val) && L<=256
    % Exclude all scored rows, including on the out-of-bag path.
    lookup = true(1,n);
    lookup(val) = false;
    target = logical(Y(val,:)');
    if o.v9
        % The single-chain sets above already exclude the scored rows.
        if ensemble, [sets,support] = occ_templates(Y(lookup,:)); end
        rule = occ_template_guard(S,target,prior,force,rule,[],sets,support);
        rule = occ_prevalence_v9(S,target,prior,force,rule,sets,support);
        if o.v11 && L>32 && nnz(X)~=nnz(X==1)
            rule = occ_cutoffs_v11(S,target,prior,rule,o.equalCost);
        end
    else
        rule = occ_template_guard(S,target,prior,force,rule,Y(lookup,:));
    end
end
if o.v12 && ~isempty(val) && nnz(X)==nnz(X==1)
    if o.v13 && sum(prior)>1.5
        rule = occ_balance_v13(S,logical(Y(val,:)'),prior,rule,ensemble);
    else
        rule = occ_balance_v12(S,logical(Y(val,:)'),prior,rule);
        if o.v13 && mean(prior)<.04 && ~all(any(Y,2)) && nnz(X)>n*sqrt(d)/2
            rule = occ_text_v13(rule,S,logical(Y(val,:)'),prior,ensemble);
        end
    end
end
keep = all(any(Y,2));
if isfield(rule,'allowEmpty') && rule.allowEmpty, keep = false; end
m.calibration = occ_rule(rule,mean(Y,1)',keep,0);
if isfield(rule,'cutoffShift')
    % Rebase on the final prevalence and keep positive cutoffs positive.
    shift = max(rule.cutoffShift,.5*m.calibration.offset);
    shift(all(Y,1) | ~any(Y,1)) = 0;
    m.calibration.offset = m.calibration.offset-shift;
    m.calibration.cutoffShift = shift;
end
m.calibration.offset(~any(Y,1)) = -1;
if rule.bonus>0
    [m.calibration.sets,m.calibration.support] = occ_templates(Y);
end
end

function bestRule = tune_rule(S,Y,prior,force,rule,sets,support,v4)
best = -Inf;
bestRule = rule;
positives = sum(Y,2);
hWeight = max(3,min(40,.25/max(eps,mean(prior))));
if v4, hWeight = max(5,hWeight); end
thresholds = unique([rule.threshold .5 .42 .36 .26 .22 .18 .15 .12 .09 .065],'stable');
for e=[0 .20 .38]
    for t=thresholds
        rule.threshold = t;
        rule.exponent = e;
        c = occ_rule(rule,prior,force,0);
        c.offset(prior<=0) = -1;
        q = quality(occ_output(S,c)>=0,Y,positives,hWeight);
        if q>best
            best = q;
            bestRule = rule;
        end
    end
end
if ~isempty(support)
    c = occ_rule(bestRule,prior,force,0);
    c.offset(prior<=0) = -1;
    c.sets = sets;
    c.support = support;
    for bonus=[.01 .025 .05 .1 .2]
        c.bonus = bonus;
        q = quality(occ_output(S,c)>=0,Y,positives,hWeight);
        if q>best
            best = q;
            bestRule.bonus = bonus;
        end
    end
end
bestRule.validationObjective = best;
end

function v = quality(P,Y,positives,hWeight)
tp = sum(P & Y,2);
den = sum(P,2)+positives;
err = P~=Y;
v = 2*mean(~any(err,1))-hWeight*nnz(err)/numel(Y) ...
    +mean(2*tp./max(1,den))+2*sum(tp)/max(1,sum(den));
end

function q = estimate(X,Y,o,columns)
[n,d] = size(X);
L = size(Y,2);
if o.v10 && d>8192 && issparse(X) && nnz(X)==nnz(X==1)
    % Screen *inside* this fit: no calibration/OOB row or test data.
    % Keep the original mask budget and sampled coordinate system.
    keep = occ_screen_v10(X,Y);
    budget = round(o.M*d);
    reduced = o;
    reduced.maskCosine = false;
    reduced.M = min(1,budget/numel(keep));
    q = estimate(X(:,keep),Y,reduced,columns(keep));
    q.columns = columns;
    q.screen = keep;
    q.featureBudget = budget;
    for j=1:L
        q.features{j} = reshape(keep(q.features{j}),1,[]);
    end
    W = sparse(d,L);
    W(keep,:) = sparse(q.W);
    q.W = W;
    return
end
q.columns = columns;
if o.softParents, q.softParents=true; end
if o.v7, q.v7=true; end
if o.v8, q.v8=true; end
if o.v9, q.v9=true; end
if o.v10, q.v10=true; end
q.sampleCount = n;
q.prior = full(mean(Y,1))';
q.featureBudget = round(o.M*d);
q.parentBudget = round(o.k*L);
q.bias = q.prior;
q.effects = cell(1,L);
q.info = repmat({struct('converged',true,'iterations',0)},1,L);
binary = nnz(X)==nnz(X==1);
% Avoid a nearly full sparse Gram product on dense indicator text.
% Integer products stay exact. Cap the extra dense design at 32 MiB.
if o.v13 && binary && numel(X)<=2^22 && nnz(X)>=.15*numel(X)
    X=full(X);
elseif binary && nnz(X)<.18*numel(X)
    X=sparse(X);
end
q.kernel = ~binary && L<=32 && q.featureBudget>0;
q.center = [];
q.scale = [];
if ~binary && (ischar(o.standardize) || o.standardize)
    q.center = full(mean(X,1));
    q.scale = full(std(X,0,1));
    q.scale(q.scale==0) = 1;
    X = max(-5,min(5,(full(X)-q.center)./q.scale));
end
% A second slope for each input, restricted to the same direct mask.
% Only use the extra terms on well-supported, bounded-width designs.
piecewise = o.v11 && ~binary && ~q.kernel && q.featureBudget>0 && ...
    d<=512 && n>=8*d && ~isempty(q.center);
reuse = o.v5 && binary;
if q.kernel
    B = min(n,384);
    if o.v4, B = min(n,256); end
    ii = round(linspace(1,n,B));
    q.landmarks = X(ii,:);
    q.W = zeros(B,L);
else
    % One centered moment matrix supports different masks at every node.
    if piecewise
        A = [X abs(X) Y];
    elseif issparse(X)
        A = [X sparse(Y)];
    else
        A = [X Y];
    end
    if o.v9 && reuse && o.v6 && q.featureBudget>0
        [H,mu] = occ_binary_cov_v9(A,o.v10);
        clear A
    else
        mu = full(mean(A,1));
        if reuse
            H = occ_chain_gram(A);
        else
            H = full(A'*A);
        end
        clear A
        H = H-n*(mu'*mu);
    end
    % Binary cross-products are integer counts. Their centering term
    % is symmetric, so another full transpose and copy are redundant.
    if ~o.v7 || ~binary, H = (H+H')/2; end
end
if reuse
    % Only pass an unpenalized cross-product. The COS eigensolver requires
    % the feature block without the label-model regularizer on its diagonal.
    structural = o;
    if o.v6 && q.featureBudget>0
        % When a pilot will rank the columns, skip the redundant MI pass.
        hdiag = full(diag(H));
        active = find(hdiag(1:d)>1e-10);
        thin = nnz(X)<=n*sqrt(d)/2;
        singletons = nnz(Y)<=1.5*n;
        pilot = numel(active)>q.featureBudget && (singletons || ~thin);
        if pilot, structural.M=0; end
    end
    [q.order,q.parents,q.features] = occ_structure(X,Y,structural,H);
else
    [q.order,q.parents,q.features] = occ_structure(X,Y,o);
end
q.order = reshape(q.order,1,[]);
if o.v6
    q.weight = ones(L,1);
    if binary && q.featureBudget>0
        q = occ_masked_fit(q,X,Y,o,H,mu,active,pilot,thin,singletons);
        return
    end
end
if ~q.kernel
    penalty = max(.25,.14*sum(diag(H(1:d,1:d)))/n)/o.C;
    diagId = 1:size(H,1)+1:numel(H);
    reg = penalty*ones(1,d);
    width = d;
    if piecewise
        reg = [reg 2*reg];
        width = 2*d;
        q.slopeChange = zeros(d,L);
    end
    H(diagId) = H(diagId)+[reg 3*max(1,penalty)*ones(1,L)];
    q.W = zeros(d,L);
end
for j=q.order
    if q.prior(j)==0 || q.prior(j)==1, continue; end
    f = q.features{j};
    a = q.parents{j};
    if q.kernel
        % Solve in the landmark basis with the kernel Gram penalty.
        D = occ_kernel(X(:,f),q.landmarks(:,f),o.v8);
        Z = [D Y(:,a)];
        shift = mean(Z,1);
        Z = Z-shift;
        G = Z'*Z;
        G(1:B,1:B) = G(1:B,1:B)+(.11/o.C)*D(ii,:);
        G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+ ...
            [1e-6*ones(1,B) 6*ones(1,numel(a))]/o.C;
        R = chol((G+G')/2);
        w = R\(R'\(Z'*(Y(:,j)-q.prior(j))));
        q.W(:,j) = w(1:B);
        q.effects{j} = w(B+1:end);
    else
        direct = f;
        if piecewise, direct = [f d+f]; end
        id = [direct width+a];
        if isempty(id), continue; end
        shift = mu(id);
        R = chol(H(id,id));
        w = R\(R'\H(id,width+j));
        q.W(f,j) = w(1:numel(f));
        if piecewise, q.slopeChange(f,j) = w(numel(f)+1:numel(direct)); end
        q.effects{j} = w(numel(direct)+1:end);
    end
    q.bias(j) = q.prior(j)-shift*w;
end
end
