function [pred,scores] = mlc_label_predict(X,Y,T,ratio,method)
%MLC_LABEL_PREDICT Encode training responses, regress and decode once.
validateattributes(X,{'numeric','logical'},{'real','2d','finite','nonempty'});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
validateattributes(Y,{'numeric','logical'},{'real','2d','finite','nonempty','ncols',size(X,1)});
validateattributes(ratio,{'numeric'},{'real','scalar','>',0,'<=',1});
X = double(X);
T = double(T);
Y = double(Y);
M = max(1,round(size(Y,1)*double(ratio)));
lambda = 0.1;
switch method
    case 'cplst'
        [Z,V,shift] = cplst_encode(Y',M,X,lambda);
    case 'plst'
        [Z,V,shift] = plst_encode(Y',M);
    case 'faie'
        [Z,V] = FaIE_encode(Y',M,X,lambda);
        shift = zeros(1,size(Y,1));
    otherwise
        error('MLC:Encoding','Unknown label encoder.');
end

if strcmp(method,'plst')
    W = ridgereg(Z,X,lambda);
    z = bsxfun(@plus,T*W(2:end,:),W(1,:));
else
    % The chain is trained on signed real-valued coordinates. Decode its
    % raw scores instead of its thresholded labels.
    [~,z] = CCridge(X,Z',T);
    z = z';
end
[pred,raw] = round_linear_decode(z,V,shift);
scores = raw';
end
