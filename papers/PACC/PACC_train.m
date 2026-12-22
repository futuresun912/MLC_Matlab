function model=PACC_train(X,Y,opts)
%PACC_TRAIN Polytree-augmented classifier chains, Sun & Kudo (IJCAI 2015).
%   model = PACC_train(X,Y) uses the conference algorithm. Rows are
%   examples, Y is N-by-L with entries 0 or 1. No test inputs are needed.
%   model = PACC_train(X,Y,struct('mode','enhanced')) adds kernel evidence.
%   See README.md for experimental choices left open by the article.
if nargin<3, opts=struct(); end
validateattributes(X,{'numeric','logical'},{'2d','real','nonempty','finite'});
validateattributes(Y,{'numeric','logical'},{'2d','real','nonempty','binary'});
[n,d]=size(X); L=size(Y,2);
if size(Y,1)~=n || n<3
    error('PACC:Size','Use at least three training rows and matching X and Y.');
end
o=pacc_options(opts,d,L);
X=double(X);Y=full(double(Y));
clock=tic;
switch o.structure
    case 'conditional'
        [weights,search]=pacc_cmi(X,Y,o);
    case 'marginal'
        weights=pacc_mi(Y);
        search=struct('method','marginal','holdoutRows',0,'orderedPairs',0,'iterationLimitHits',0, ...
            'baseLimitHits',0,'maxGradient',0);
end
[parents,order,edges,graph]=pacc_orient(weights,Y,o.maxParents,o.alpha);
graph.weights=weights;
graph.search=search;
cost.graph=toc(clock);
clock=tic;
[Z,t]=pacc_scale(X,[],o.categorical);
% Column-wise training commutes because only observed parent labels enter.
node=pacc_logit(Z,Y,parents,o.lambda,o.steps,o.tolerance);
cost.nodes=toc(clock);
model=struct('options',o,'dimension',d,'labels',L,'prior',mean(Y,1), ...
    'parents',{parents},'edges',edges,'order',order,'graph',graph, ...
    'transform',t,'node',node,'allNonempty',all(any(Y,2)));
cost.auxiliary=0;
if strcmp(o.mode,'enhanced')
    clock=tic; model.aux=pacc_auxfit(Z,Y,t.binary,o); cost.auxiliary=toc(clock);
end
model.cost=cost;
end
