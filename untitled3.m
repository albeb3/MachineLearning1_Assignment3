% Task 1: Caricare il dataset
[training_set, training_set_classes] = loadMNIST(0);
[test_set, test_set_classes] = loadMNIST(1);

num_classes = size(unique(test_set_classes), 1);
k_values = [1, 2, 3, 4, 5, 10, 15, 20, 30, 40, 50];

% Inizializzazione delle matrici per le metriche
sensitivity = zeros(numel(k_values), num_classes);
specificity = zeros(numel(k_values), num_classes);
precision = zeros(numel(k_values), num_classes);
F_measure = zeros(numel(k_values), num_classes);

for class_idx = 1:1%num_classes
    training_target_new = training_set_classes;
    training_target_new(training_target_new ~= class_idx) = 0;
    test_target_new = test_set_classes(1:3000, :);
    test_target_new(test_target_new ~= class_idx) = 0;

    figure;
    for k_idx = 1:numel(k_values)
        [pred_class, acc] = compute_knn(training_set, training_target_new, test_set(1:3000, :), k_values(k_idx), test_target_new(1:3000, :));
        c = confusionmat(test_target_new(1:3000, :), pred_class);
        subplot(2,6,j)
        confusionchart(test_target_new(1:3000, :), pred_class);
        % Calculate sensitivity and specificity
        TP = c(1, 1);  % true positive
        FN = c(1, 2);  % false negative
        TN = c(2, 2);  % true negative
        FP = c(2, 1);  % false positive      
        
        sensitivity(k_idx, class_idx) = TP / (TP + FN);
        specificity(k_idx, class_idx) = TN / (TN + FP);
        precision(k_idx, class_idx) = TP / (TP + FP);
        F_measure(k_idx, class_idx) = 2 * (precision(k_idx, class_idx) * sensitivity(k_idx, class_idx)) / (precision(k_idx, class_idx) + sensitivity(k_idx, class_idx));
    end

    fprintf("Sensitivity for class %d:\n", class_idx);
    disp(sensitivity(:, class_idx));
    fprintf("Specificity for class %d:\n", class_idx);
    disp(specificity(:, class_idx));
    fprintf("Precision for class %d:\n", class_idx);
    disp(precision(:, class_idx));
    fprintf("F_measure for class %d:\n", class_idx);
    disp(F_measure(:, class_idx));
end
