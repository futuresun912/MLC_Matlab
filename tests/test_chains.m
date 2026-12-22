function test_chains()
%TEST_CHAINS Compare shared ridge factors with independent prefix solves.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(root,'method')));
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(103,'twister');
% Cross the decoder block boundary with nonbinary latent targets. Include
% wide, tall, rank-deficient, sparse, integer and intercept-only designs.
for shape = [38 8; 9 33; 1 2; 12 0]'
    n = shape(1); d = shape(2); L = 35;
    A = randi(9,n+4,d);
    if d > 1, A(:,2) = A(:,1); end
    Y = 2*randn(L,n);
    Y(1:2,:) = [zeros(1,n); ones(1,n)];
    Y(end,:) = Y(3,:);
    order = randperm(L);
    for data = {A,sparse(A),int16(A)}
        X = data{1}(1:n,:);
        T = data{1}(n+1:end,:);
        [H,F] = CCridge(X,Y,T,order',0.25);
        [Q,R] = reference(double(X),Y,double(T),order,0.25);
        close_scores(F,R);
        assert(isequal(H,Q));
        [~,scores] = BRridge(X,Y,T,0.25);
        close_scores(scores,fit_predict(double(X),Y,double(T),0.25));
        D = double(X);
        for penalty = [0 0.25]
            P = ridgereg_pinv(X,penalty);
            close_scores(ridgereg_solve(X,Y',penalty),P*Y');
            close_scores(ridgereg_hat(X,penalty,Y'),D*P*Y');
            close_scores(ridgereg_hat(X,penalty),D*P);
        end
    end
end
X = randn(41,9);
Y = double(rand(17,41)<0.3);
T = randn(12,9);
seed = rng;
[H,F] = CCridge(X,Y,T);
next = rng;
rng(seed);
order = randperm(size(Y,1));
assert(isequal(rng,next));
[Q,R] = reference(X,Y,T,order,0.1);
assert(isequal(H,Q));
close_scores(F,R);
[Q,R] = CCridge(sparse(X),sparse(Y),sparse(T(1,:)),order);
assert(isequal(Q,H(:,1)));
close_scores(R,F(:,1));
assert(isequal(size(CCridge(X,Y,T([],:))),[17 0]));
assert(isequal(size(CCridge(X,Y([],:),T)),[0 12]));
assert(isequal(size(BRridge(X,Y(1,:),T(1,:))),[1 1]));
% Integer and logical casts must precede arithmetic and bias padding.
assert(isequal(BRridge(uint8(X>0),int8(Y),logical(T>0)), ...
               BRridge(double(X>0),Y,double(T>0))));
% Shared ensemble factors must consume exactly the same permutations.
rng(seed);
[H,F] = EMLC(X,Y,T,4,@CCridge);
next = rng;
rng(seed);
votes = zeros(size(F));
for i = 1:4
    votes = votes + reference(X,Y,T,randperm(size(Y,1)),0.1);
end
assert(isequal(rng,next) && isequal(F,votes/4) && isequal(H,round(F)));
% Refit every label group from scratch, adding completed groups explicitly.
for j = 1:4
    rng(100+j,'twister');
    [H,F] = metaCC(X,Y,T);
    next = rng;
    rng(100+j,'twister');
    [Q,R] = reference_groups(X,Y,T);
    assert(isequal(rng,next) && isequal(H,Q));
    close_scores(F,R);
end
[A,B] = metaCC(X,zeros(size(Y)),T);
assert(~any(A(:)) && ~any(B(:)));
% Previously the last several labels could disappear under block rounding.
rng(seed);
[H,F] = rCC(X,Y,T,13);
rng(seed);
order = randperm(size(Y,1));
R = zeros(size(F));
for i = 1:numel(order)
    J = order(max(1,i-1):i-1);
    R(order(i),:) = fit_predict([X Y(J,:)'],Y(order(i),:), ...
                              [T round(R(J,:))'],0.1);
end
close_scores(F,R);
assert(isequal(H,double(R>=0.5)));
% Labels not sampled by any member must have finite prevalence fallback.
Y = [ones(1,41); zeros(16,41)];
[H,F] = EnMLC(X,Y,T,[1; 0.01; 1],1,@CCridge);
assert(isequal(H,Y(:,1:12)) && all(isfinite(F(:))));
% No bit packing, even when a group may exceed the machine word length.
H = LPridge(X,zeros(280,41),T);
assert(isequal(H,zeros(280,12)));
must_fail(@()CCridge(X,Y,T,ones(1,17)));
must_fail(@()CCridge(X,Y,T,[],0));
must_fail(@()CCridge(X,Y(:,1:end-1),T));
must_fail(@()CCridge(X,Y,T(:,1:end-1)));
must_fail(@()BRridge(X,NaN(size(Y)),T));
must_fail(@()ridgereg_solve(X,Y',-1));
must_fail(@()EMLC(X,Y,T,0,@CCridge));
fprintf('PASS ridge, sparse and wide solves, latent chains, ensembles and groups.\n');
end

function F = fit_predict(X,Y,T,lambda)
A = full([ones(size(X,1),1) X]);
B = full([ones(size(T,1),1) T]);
W = (A'*A + lambda*eye(size(A,2))) \ (A'*Y');
F = (B*W)';
end

function [H,F] = reference(X,Y,T,order,lambda)
F = zeros(size(Y,1),size(T,1));
for j = 1:numel(order)
    P = order(1:j-1);
    F(order(j),:) = fit_predict([X Y(P,:)'],Y(order(j),:), ...
                                [T round(F(P,:))'],lambda);
end
H = min(1,max(0,round(F)));
end

function [H,F] = reference_groups(X,Y,T)
L = size(Y,1);
group = litekmeans(Y,ceil(L/5));
H = zeros(L,size(T,1));
F = H;
for g = 1:max(group)
    J = find(group == g);
    k = numel(J);
    if k == 0, continue; end
    if k == 1
        F(J,:) = fit_predict(X,Y(J,:),T,0.1);
        H(J,:) = double(F(J,:)>=0.5);
    elseif k == 2
        [H(J,:),F(J,:)] = reference(X,Y(J,:),T,randperm(k),0.1);
    else
        for i = 1:2
            F(J,:) = F(J,:) + 0.5*reference(X,Y(J,:),T,randperm(k),0.1);
        end
        H(J,:) = round(F(J,:));
    end
    X = [X Y(J,:)']; %#ok<AGROW>
    T = [T H(J,:)']; %#ok<AGROW>
end
end

function close_scores(F,R)
assert(isequal(size(F),size(R)) && all(isfinite(F(:))));
assert(norm(F(:)-R(:),inf) < 1e-8*max(1,norm(R(:),inf)));
end

function must_fail(f)
try
    f();
catch
    return
end
error('MLC:ExpectedFailure','Expected invalid arguments to be rejected.');
end
