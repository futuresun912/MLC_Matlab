function test_reduction()
%TEST_REDUCTION Check optimized projections against small explicit systems.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(root,'method')));
state = rng;
cleanup = onCleanup(@()rng(state)); %#ok<NASGU>
rng(173,'twister');
% Cover primal, dual, sparse, more labels than examples and exact ties.
for dims = [47 8 6; 17 32 6; 12 7 19]'
    n = dims(1); d = dims(2); L = dims(3);
    X = randn(n,d);
    X(:,end) = X(:,1);
    X(:,2) = 0.1;
    T = randn(5,d);
    Y = double(rand(L,n) > .55);
    Y(:,1) = 0; Y(1,:) = 0; Y(2,:) = Y(3,:);
    for input = {X,sparse(X)}
        features(input{1},T,Y);
        responses(input{1},T,Y);
    end
end
X = randn(17,5);
Y = double(rand(4,17)>.3);
same = rng;
H = Y_decompose(Y,'opls');
assert(isequal(H,Y_decompose(Y,'pls')));
close_enough(H,bsxfun(@minus,Y',mean(Y',1)));
assert(norm(H-Y_decompose(Y,'cca'),'fro') > .01);
opts = struct('type','opls','alg','2s','reg_2norm',0,'k',2);
C = bsxfun(@minus,X,mean(X,1));
[W,W1,W2] = TwoStage_DR(C',Y,opts);
close_enough(W1,pinv(C)*H);
close_enough(W,W1*W2);
assert(size(W,2)==2 && isequal(rng,same));
opts.reg_2norm = 1; opts.k = -1;
U = OPLS(X',Y,opts);
[~,~,V] = DRwrapper(X,X,Y,'OPLS');
close_enough(U*U',V*V');

% All-zero and constant inputs, isolated vertices and empty tests.
for T = {X(1,:),X([],:)}
    for alg = {'PCA','CCA','OPLS','HSL'}
        [A,B,W] = DRwrapper(.1*ones(size(X)),T{1},Y,alg{1});
        assert(~any(W(:)) && ~any(A(:)) && ~any(B(:)));
        [A,B] = DRwrapper(X,T{1},zeros(size(Y)),alg{1});
        assert(size(B,1)==size(T{1},1) && all(all(isfinite([A;B]))));
    end
    for fun = {@CPLST,@PLST,@FaIE}
        [h,s] = fun{1}(sparse(X),zeros(size(Y)),T{1},.01);
        assert(isequal(size(h),[4,size(T{1},1)]) && ~any(h(:)) && ~any(s(:)));
    end
end
[h,s] = round_linear_decode([-2 .5 2.7],eye(3));
assert(isequal(h,[0;1;1]) && isequal(s,[-2 .5 2.7]));
must_fail(@()DRwrapper(X,X,Y,'invalid'));
must_fail(@()mlc_pca(X,X,1.2));
must_fail(@()CPLST(X,Y,X,0));
fprintf('PASS exact supervised reductions, centered PCA and label encoders.\n');
end

function features(X,T,Y)
[n,d] = size(X);
C = bsxfun(@minus,full(X),full(mean(X,1)));
[~,~,V] = svd(C,'econ');
[A,B,U,mu] = mlc_pca(X,T,.4);
r = min(rank(C),round(.4*d));
close_enough(U*U',V(:,1:r)*V(:,1:r)');
close_enough(A,C*U);
close_enough(B,bsxfun(@minus,T,mu)*U);
for alg = {'OPLS','CCA','HSL'}
    [A,B,W] = DRwrapper(X,sparse(T),sparse(Y),alg{1});
    [A2,~,W2] = DRwrapper(X,T+100,Y,alg{1});
    close_enough(A2,A);
    close_enough(W2,W);
    close_enough(A,X*W);
    close_enough(B,T*W);
    switch alg{1}
        case 'OPLS'
            H = Y';
        case 'CCA'
            [U,~,V] = svd(Y,'econ');
            r = rank(Y);
            H = V(:,1:r)*U(:,1:r)';
        case 'HSL'
            H = Y';
            degree = H*sum(H,1)';
            H = bsxfun(@rdivide,H,sqrt(max(1,degree)));
    end
    H = bsxfun(@minus,H,mean(H,1));
    P = C'*H;
    G = C'*C + eye(d);
    % All nonzero generalized eigenvectors are retained in these cases.
    assert(size(W,2)==rank(P) && size(W,2) < n);
    close_enough(W'*G*W,eye(size(W,2)));
    close_enough(W*(W'*P),G\P);
end
end

function responses(X,T,Y)
n = size(X,1); d = size(X,2);
C = bsxfun(@minus,Y',mean(Y',1));
[Z,V,mu] = plst_encode(Y',3);
close_enough(mu,mean(Y',1));
check_basis(V,C'*C);
close_enough(Z,C*V);
for lambda = [.1 0]
    if lambda > 0
        hat = full(X)*((full(X'*X)+lambda*eye(d))\full(X'));
    else
        hat = full(X)*pinv(full(X));
    end
    assert(isequal(size(hat),[n n]));
    [Z,V] = cplst_encode(Y',3,X,lambda);
    check_basis(V,C'*hat*C);
    close_enough(Z,C*V);
    [Z,V] = FaIE_encode(Y',3,X,lambda);
    check_basis(Z,Y'*Y+.1*hat);
    close_enough(V,Y*Z);
end
for fun = {@CPLST,@PLST,@FaIE}
    state = rng;
    [h,s] = fun{1}(X,sparse(Y),T,.8);
    assert(isequal(size(h),[size(Y,1),size(T,1)]) && all(isfinite(s(:))));
    assert(isequal(h,double(s>=.5)));
    rng(state);
    [~,q] = fun{1}(X,Y,T(1,:),.8);
    close_enough(q,s(:,1));
end
end

function check_basis(V,G)
[U,S] = eig((G+G')/2);
[~,idx] = sort(diag(S),'descend');
U = U(:,idx(1:3));
close_enough(V*V',U*U');
end

function close_enough(A,B)
assert(isequal(size(A),size(B)) && norm(A-B,'fro') < 1e-7*max(1,norm(B,'fro')));
end

function must_fail(f)
try
    f();
catch
    return
end
error('MLC:Test','Invalid input was accepted.');
end
