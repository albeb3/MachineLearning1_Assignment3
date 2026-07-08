[training_set, training_set_classes] = loadMNIST(0);
[test_set, test_set_classes] = loadMNIST(1);

[subset_training_set,subset_training_classes] = select_random_subset(training_set,training_set_classes,0.05);
%[subset_test_set, subset_test_classes] = select_random_subset(test_set,test_set_classes,0.05);
%indici_righe = compute_knn(subset_training_set, subset_training_classes, test_set, 10, test_set_classes);

k_values = [1,2,3,4,5,10,15,20,30,40];
rowNames = cell(10, 1);
for i = 1:10
    rowNames{i} = ['Class = ', num2str(i)];
end
    colNames = cell(size(k_values,2), 1);
for i = 1:size(k_values,2)
    colNames{i} = ['K = ', num2str(k_values(i))];
end
results = zeros(10,size(k_values,2));
for i=1:10
    training_target_new = subset_training_classes;
    % codice per mantenere SOLO i valori = a 1 e assegnare quelli diversi a 0
    training_target_new(training_target_new ~= i) = 0;
    %disp(size(training_target_new));
    test_target_new = test_set_classes;
    test_target_new(test_target_new ~= i) = 0;
    %disp(size(test_target_new));
    figure
    for j=1:size(k_values,2)
        [pred_class, acc] = compute_knn(subset_training_set, training_target_new, test_set, k_values(j) , test_target_new);
        results(i, j) = acc;
        %disp(size(pred_class));
        subplot(2,5,j)
        confusionchart(test_target_new, pred_class); 
        C = confusionmat(test_target_new,pred_class);
        sensitivity=C(2,2)/(C(2,2)+C(2,1));
        specificity=C(1,1)/(C(1,1)+C(1,2))
        precision=C(2,2)/(C(2,2)+C(1,2))
        F_measure=2*(precision*sensitivity)/(precision+sensitivity)

    end
end
    T = array2table(results, 'RowNames', rowNames, 'VariableNames', colNames);
    disp(T);
function [subset_matrix, subset_classes] = select_random_subset(data_set, data_classes, subset_percentage)
    [rows,col] = size(data_set);
    % Calculate the number of rows to include in the subset
    m = subset_percentage * rows;
    m = round(m);
    % Generate a vector of random indices
    allIndices = randperm(rows);
    % Select the m rows to extract 
    randomSubset = allIndices(1:m);
    % Select the remaining rows
    %allIndices_new = allIndices(m+1:rows);
    % Extract the subset and the remaining data
    subset_matrix = data_set(randomSubset,:);
    subset_classes = data_classes(randomSubset,:);
    %remaining_mat = data_set(allIndices_new,:);
end
function [predicted_class, accuracy] = compute_knn(training_mat, target_classes, test_mat, k, test_classes)
    numb_arg = nargin;
    if (numb_arg < 4 || numb_arg >5)
        errore = "Wrong numbers of input";
        error(errore);
    end
    check_dimension(training_mat, target_classes, test_mat, k);
    % Calcola le distanze tra i punti
    distanze = pdist2(test_mat, training_mat);
    % Trova gli indici delle k distanze più corte
    [~, indici_righe] = mink(distanze, k, 2);
    % Estrai i target delle k distanze più corte
    nearest_k = target_classes(indici_righe);
    % Calcola la classe predetta
    %predicted_class = mode(nearest_k,2);
    if (numb_arg == 4) 
        predicted_class = mode(nearest_k,2);
        disp("Vector containing predicted classes for test set");
        disp(predicted_class);
    elseif (numb_arg == 5)
        predicted_class = mode(nearest_k,2);
        error_vet = (test_classes == predicted_class);
        error_percent = sum(error_vet == 0);
        error_percent = error_percent / size(error_vet,1);
        error_percent = error_percent * 100;
        accuracy = 100-error_percent;
        fprintf("Error percent: %f\n",error_percent);
        fprintf("Accuracy percent: %f\n", accuracy);
    end
end

function check_dimension(training_mat, target_classes, test_mat, k)
    [n,d] = size(training_mat);
    n_new = size(target_classes,1);
    [~, d_new] = size(test_mat);
    if (n ~= n_new)
        error("Number of rows in the training set is different from the number of rows of the correspondent classes");
    elseif (d ~= d_new)
        error("Number of columns in the training set is different from the number of columns of the test set");
    end
    if (k < 0)
        error("K used < 0, provide a k > 0");
    elseif (k > n)
        error("K used is > than number of rows of the training set: %d, provide a k < than %d",n,n);
    end
    end


