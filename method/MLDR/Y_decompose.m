function H = Y_decompose(Y, tech_option)
% This function deals with the general eigenvalue problem
%        (XX^T)^+ (X S X^T) w = lambda * w, where S = HH^T
% Note that S is n-by-n, and H is n-by-k. Specificaly, this function decompose S = H*H'
% where S is defined using Y, and the matrix H is returned in this function.
% ~~~~~~~~~~ The techniques implememted by this function (or interface) incldue
% 1. CCA
% 2. Orthonormal partial least squares
% 3. Hypergraph spectral learning
%       3.1 Clique Expansion
%       3.2 Star Expansion
% ============= Input Description ============
% Y: k-by-n matrix, the label matrix. Y(i, j) is either 1 or 0.
% ============= Output Description ===========
% H: n-by-k matrix, where k is usually the number of labels (classes).
%
% Copyright(c) Liang Sun (sun.liang@asu.edu), Shuiwang Ji (shuiwang.ji@asu.edu), and Jieping Ye (jieping.ye@asu.edu), Arizona State Univerisity
%

% 'opls' is passed by OPLS.m, while older callers also use 'pls'.
if nargin < 2, tech_option = 'cca'; end
Y = double(Y);
switch lower(char(tech_option))
    case 'cca'
        % Remove the null singular vectors before forming the polar factor.
        [U,S,V] = svd(full(Y),'econ');
        k = min(size(Y));
        s = diag(S(1:k,1:k));
        r = nnz(s > max(size(Y))*eps(max(s)));
        H = V(:,1:r)*U(:,1:r)';
    case {'opls','pls'}
        H = Y';
    case {'clique','star','zhou'}
        % Isolated training instances and absent labels have zero
        % incidence. Normalize the nonempty subgraph and scatter back.
        incidence = double(Y' == 1);
        rows = any(incidence,2);
        cols = any(incidence,1);
        H = zeros(size(incidence));
        if any(rows)
            part = incidence(rows,cols);
            switch lower(char(tech_option))
                case 'clique'
                    H(rows,cols) = clique_expn_fact(part);
                case 'star'
                    H(rows,cols) = star_expn_fact(part);
                case 'zhou'
                    H(rows,cols) = Zhou_Laplacian_fact(part);
            end
        end
    case 'lda'
        H = bsxfun(@rdivide,double(Y'==1),sqrt(max(1,full(sum(Y==1,2))')));
    otherwise
        error('MLC:TargetFactor','Unknown target factorization.');
end
H = bsxfun(@minus,full(H),full(mean(H,1)));
% The polar factor of an all-constant label matrix can contain roundoff.
if strcmpi(tech_option,'cca') && norm(H,'fro') <= max(size(Y))*eps
    H(:) = 0;
end
end
