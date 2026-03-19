clc; clear; close all; warning off all;

load data.mat data

datastring = data(:,1);
targetlatih = data(:,3);
fitur = str2double(data(:,4:22));
fiturlatih = [fitur(:,1:4) fitur(:,14:19)];

knn= [1,3,5,7,9];

% folder = 'fcv_files';
% % if ~exist(folder, 'dir')
% %     mkdir(folder);
% % end
% for x = 1:10
% %     fcv = cvpartition(targetlatih,'KFold',10);
% %     filesfcv = sprintf('%s/fcv_%d.mat', folder,x);
% %     save(filesfcv,'fcv');
% 
%     savedfilesfcv = fullfile(folder,sprintf('fcv_%d.mat',x));
%     load(savedfilesfcv, 'fcv');

%     fcv = cvpartition(targetlatih,'KFold',10);
%     save fcv.mat fcv
load cv.mat cv
    for k = 1:numel(knn)
        indekskNN = knn(k);
        for i = 1:cv.NumTestSets
            indekslatih = training(cv,i);
            indeksuji = test(cv,i);
        
            datalatih = fiturlatih(indekslatih,:);
            kelaslatih = targetlatih(indekslatih,:);
            datauji = fiturlatih(indeksuji,:);
            kelasuji = targetlatih(indeksuji,:);
        
            mdl = fitcknn(datalatih,kelaslatih,'NumNeighbors',indekskNN);
            output{i} = predict(mdl,datauji);
        
            prediksi = confusionmat(kelasuji,output{i});
            akurasifold{i} = sum(diag(prediksi)) / sum(prediksi(:))*100;
            akurasifold = akurasifold';
            rata2akurasifold = sum(cell2mat(akurasifold))/10;
            n_file{i} = datastring(indeksuji);
        
            foldData = struct('NamaCitra', n_file, ...
                        'NilaiCiri', datauji, ...
                        'KelasHasil', kelasuji, ...
                        'KelasKlasifikasi', output);
            detail{i} = foldData(i);
                    
        end
        fulldata{k} = detail;
        
    akurasitiapkNN(:,k) = cell2mat(akurasifold);
    rata2akurasitiapkNN(1,k) = round(rata2akurasifold,2);
    
%     akurasi(x,k) = rata2akurasitiapkNN(k);
%     rata2akurasix(1,k) = round(mean(akurasi(:,k)),2);

    end
%     finalakurasi = round(mean(rata2akurasix),2);
    
% end
