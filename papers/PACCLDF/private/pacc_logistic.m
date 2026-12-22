function node = pacc_logistic(X,Y,features,parents,lambda)
%PACC_LOGISTIC Fit the label-conditional models of equations (15) and (16).
% The intercept is unpenalized. Continuous features use training statistics.
% Binary features and parent labels keep their original 0/1 units.
[n,d] = size(X);
L = size(Y,2);
node.bias = zeros(1,L);
node.beta = sparse(d,L);
node.coef = cell(1,L);
for j = 1:L
    y = full(double(Y(:,j)));
    count = sum(y);
    fj = features{j};
    pj = parents{j};
    if count == 0 || count == n
        % The intercept has no finite MLE for a single class.
        node.bias(j) = 35 * sign(2*count - n);
        node.coef{j} = zeros(numel(pj),1);
        continue
    end
    A = full(double([X(:,fj), Y(:,pj)]));
    varying = max(A,[],1) > min(A,[],1);
    A = A(:,varying);
    center = zeros(1,size(A,2));
    scale = ones(1,size(A,2));
    numeric = any(A ~= 0 & A ~= 1,1);
    if any(numeric)
        center(numeric) = mean(A(:,numeric),1);
        scale(numeric) = std(A(:,numeric),0,1);
        A = bsxfun(@rdivide,bsxfun(@minus,A,center),scale);
    end
    u = solve_logit([ones(n,1), A],y,lambda,log(count/(n-count)));
    slopes = zeros(numel(varying),1);
    slopes(varying,:) = u(2:end,:) ./ scale';
    % Fold the training transform into the linear predictor.
    node.bias(j) = u(1) - center * slopes(varying,:);
    if ~isempty(fj)
        node.beta(fj,j) = slopes(1:numel(fj));
    end
    node.coef{j} = slopes(numel(fj)+1:end,:);
end
end

function u = solve_logit(A,y,lambda,bias)
% Damped Newton on the summed logistic loss plus lambda * ||slopes||^2.
k = size(A,2);
u = [bias; zeros(k-1,1)];
ridge = [0; repmat(2*lambda,k-1,1)];
for iter = 1:40
    z = A*u;
    p = 1 ./ (1 + exp(-z));
    g = A'*(p-y) + ridge.*u;
    if norm(g,inf) < 1e-8
        break
    end
    Z = bsxfun(@times,A,sqrt(p.*(1-p)));
    H = Z'*Z + diag(ridge);
    step = H \ g;
    decrease = g'*step;
    loss = objective(z,y,u,lambda);
    if decrease <= 1e-14*(1+loss)
        break
    end
    dz = A*step;
    alpha = 1;
    while objective(z-alpha*dz,y,u-alpha*step,lambda) > loss - 1e-4*alpha*decrease
        alpha = 0.5*alpha;
        if alpha < eps
            return
        end
    end
    u = u - alpha*step;
end
end

function loss = objective(z,y,u,lambda)
loss = sum(max(z,0) - y.*z + log1p(exp(-abs(z)))) + lambda*sum(u(2:end).^2);
end
