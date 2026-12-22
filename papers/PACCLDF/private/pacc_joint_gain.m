function gain = pacc_joint_gain(X,Y,mi)
%PACC_JOINT_GAIN Supplement marginal MI with a regularized joint screen.
% The predictor is discarded. Only the ordering of the original columns
% enters the model, so prediction never requires an uncapped ridge model.
[n,d] = size(X);
binary = all(X(:)==0 | X(:)==1);
% A linear contribution can miss bounded regions with similar scales.
% In that case use the discretized MI screen without a slope proxy.
design = pacc_local_design(X,Y,Inf,n);
if design.prototype
    gain = zeros(size(mi));
    return
end
mu = mean(X,1);
X = X-mu;
energy = sum(X.^2,1);
if binary
    ridge = max(0.5,0.4*mean(energy));
else
    X = X./sqrt(max(eps,energy/n));
    ridge = 0.25*n;
end
% Solve the smaller of the feature and observation systems.
Y = Y-mean(Y,1);
if d<=n
    G = X'*X;
    G(1:d+1:end) = G(1:d+1:end)+ridge;
    B = G \ (X'*Y);
else
    G = X*X';
    G(1:n+1:end) = G(1:n+1:end)+ridge;
    B = X'*(G \ Y);
end
% Zeroing coefficient i while holding all others fixed increases the
% penalized squared loss by (||x_i||^2+ridge)*B_i^2. Divide by target
% variation. Use one half of this ratio alongside MI in nats.
cost = sum(X.^2,1)'+ridge;
gain = 0.5*(cost.*B.^2)./max(eps,sum(Y.^2,1));
gain(mi<=0) = 0;
end
