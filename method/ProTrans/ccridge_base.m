function [B,S] = ccridge_base(X,Y,Xt,lambda)
%CCRIDGE_BASE Fit the shared feature part of BR or an entire ridge chain.
%   B has one row per test example and one column per target.
%   Request S for the residual label system (see ridgereg_solve).
validateattributes(Xt,{'numeric','logical'},{'real','2d'});
if size(Xt,2) ~= size(X,2)
    error('MLC:TestSize','Training and test feature counts must match.');
end
if issparse(Xt), values = nonzeros(Xt); else, values = Xt(:); end
if any(~isfinite(values)), error('MLC:Finite','Test features must be finite.'); end
if nargout > 1
    validateattributes(lambda,{'numeric'},{'real','scalar','finite','positive'});
    [W,S] = ridgereg(Y',X,lambda);
else
    W = ridgereg(Y',X,lambda);
end
B = bsxfun(@plus,double(Xt)*W(2:end,:),W(1,:));
end
