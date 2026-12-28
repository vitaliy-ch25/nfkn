% Reference values from the archived MATLAB code, run with GNU Octave.
% make_reference(toolbox, msfnn, out): folders of the NFKN toolbox
% (doi:10.5281/zenodo.24875216) and of the MS-FNN archive
% (doi:10.5281/zenodo.24889461), and the output folder.
function make_reference(toolbox, msfnn, out)
  warning('off','all'); set(0,'defaultfigurevisible','off');
  wd=tempname(); mkdir(wd); old=cd(wd);
  addpath(msfnn);
  x=[-5 -.2 0 .1 .25 .4 .5 .625 .99 1 1.3 7]';
  for q=1:4
    m=5; dx=0; k=m; if q>2, k=m+2; dx=1/(m-1); end
    c=linspace(-dx,1+dx,k); w=sin(1:k);
    [mf,a]=nfssynapse(x,c,w,q); a(~isfinite(a))=0;
    w_(out,sprintf('basis%d',q),[x mf a]);
  end
  [X1,X2]=ndgrid(linspace(-1,2,9),linspace(0,3,8)); X=[X1(:) X2(:)];
  Y=[sin(2*X(:,1)).*cos(X(:,2)) X(:,1).*X(:,2)/3]; w_(out,'data',[X Y]);
  % MS-FNN: 3 layers, orders 2,3,4, RPROP for hidden layers, LS for the output
  net=newnfsnet([X Y],[3 2 2],{4 5 4},{2 3 4});
  net=init_pca([X Y],net); save_net(out,'rprop0',net.W);
  [net,R]=trainls_([X Y],net,30,[0 0 0 1e-5 -1 0 1000 1 1000 0]);
  save_net(out,'rprop1',net.W); w_(out,'rprop_rmse',R(:));
  % one layer, cubic, single LS solve
  net=newnfsnet([X Y],2,{5},{4}); [net,R]=trainls_([X Y],net,1,[0 0 0 1e-5 .1 0 1000 1 1000 0]);
  w_(out,'single_rmse',R(:));
  rmpath(msfnn); addpath(toolbox);
  % FKN: rescaling to [0,1], alternating LS
  net=newnfkn(2,2,[4 5],[4 6],[X Y]);
  [net,R]=trainfkn([X Y],net,8,[0 0 0 1e-3 1e-3]);
  w_(out,'fkn_rmse',R(:)); save_net(out,'fkn1',{net.W1,net.W2});
  % The same with the ridge relative to the largest eigenvalue: the lines
  % "ev=eig(...)" and "reg=max(ev)*opts(...)" of trainfkn are commented out
  % in the archive and are switched on here
  src=fileread(which('trainfkn'));
  src=regexprep(src,'%\s*(ev=eig\(|reg[12]=max\(ev\))','$1');
  src=strrep(src,'=trainfkn(','=trainfkn_rel(');
  f=fopen(fullfile(wd,'trainfkn_rel.m'),'w'); fputs(f,src); fclose(f); addpath(wd); rehash;
  net=newnfkn(2,2,[4 5],[4 6],[X Y]);
  [net,R]=trainfkn_rel([X Y],net,8,[0 0 0 1e-4 1e-4]);
  w_(out,'fkn_relative_rmse',R(:));
  cd(old);
end
function w_(out,name,M)
  dlmwrite(fullfile(out,[name '.csv']),M,'precision','%.17g');
end
function save_net(out,name,W)
  for i=1:numel(W), w_(out,sprintf('%s_W%d',name,i),W{i}); end
end
function varargout=trainls_(varargin)   % the archive names the function trainnfsn
  [varargout{1:nargout}]=trainls(varargin{:});
end
