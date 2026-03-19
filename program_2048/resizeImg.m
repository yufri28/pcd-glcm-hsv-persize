clc; clear;
close all; warning off all;

kelas = ["Baik","Cukup Baik","Kurang Baik"];
% citra asli
for i = 1:numel(kelas)
    folder = kelas(i);
    path = fullfile('training',folder);
    file = dir(fullfile(path, '*.jpg'));
    for j = 1:numel(file)

        fullpath = fullfile(path,file(j).name);
        img = imread(fullpath);
        imgresized = imresize(img,[256 256]);

        resizedFolder = fullfile('trainingResized', char(folder));
        if ~exist(resizedFolder,'dir')
            mkdir(resizedFolder);
        end
        imwrite(imgresized, fullfile(resizedFolder, file(j).name));
    end
end



