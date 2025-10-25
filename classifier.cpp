#include "mnist/classifier.hpp"
#include "mnist/constants.hpp"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <map>

namespace mnist {
    
    // Classifier base class
    Classifier::Classifier() : training_data(nullptr), num_classes(10) {}
    
    void Classifier::train(const std::vector<std::unique_ptr<Data>>& train_data) {
        training_data = const_cast<std::vector<std::unique_ptr<Data>>*>(&train_data);
        std::cout << "Clasificador entrenado con " << train_data.size() << " muestras" << std::endl;
    }
    
    double Classifier::evaluate(const std::vector<std::unique_ptr<Data>>& test_data) {
        if (!training_data || training_data->empty()) {
            std::cerr << "Error: El clasificador no ha sido entrenado" << std::endl;
            return 0.0;
        }
        
        int correct_predictions = 0;
        int total_predictions = test_data.size();
        
        std::cout << "Evaluando " << total_predictions << " muestras de prueba..." << std::endl;
        
        // Para no tardar demasiado, evaluamos una muestra cada 10 si hay muchas
        int step = (total_predictions > 1000) ? total_predictions / 100 : 1;
        int evaluated = 0;
        
        for (size_t i = 0; i < test_data.size(); i += step) {
            int predicted = predict(*test_data[i]);
            int actual = test_data[i]->getLabel();
            
            if (predicted == actual) {
                correct_predictions++;
            }
            
            evaluated++;
            
            if (evaluated % 100 == 0) {
                std::cout << "Evaluadas " << evaluated << " muestras..." << std::endl;
            }
        }
        
        double accuracy = static_cast<double>(correct_predictions) / evaluated;
        std::cout << "Precisión: " << (accuracy * 100) << "% (" 
                  << correct_predictions << "/" << evaluated << " correctas)" << std::endl;
        
        return accuracy;
    }
    
    // KNN Classifier
    KNNClassifier::KNNClassifier(int k_value) : k(k_value) {}
    
    void KNNClassifier::setK(int k_value) {
        k = k_value;
    }
    
    double KNNClassifier::calculateDistance(const std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() != b.size()) return -1;
        
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }
    
    int KNNClassifier::predict(const Data& test_data) {
        if (!training_data || training_data->empty()) {
            return -1;
        }
        
        const auto& test_features = test_data.getFeatureVector();
        
        // Calcular distancias a todos los datos de entrenamiento
        std::vector<std::pair<double, int>> distances;
        distances.reserve(training_data->size());
        
        for (const auto& train_sample : *training_data) {
            double distance = calculateDistance(test_features, train_sample->getFeatureVector());
            distances.emplace_back(distance, train_sample->getLabel());
        }
        
        // Ordenar por distancia
        std::sort(distances.begin(), distances.end());
        
        // Tomar los k vecinos más cercanos
        std::map<int, int> class_votes;
        int k_neighbors = std::min(k, static_cast<int>(distances.size()));
        
        for (int i = 0; i < k_neighbors; ++i) {
            class_votes[distances[i].second]++;
        }
        
        // Encontrar la clase con más votos
        int predicted_class = -1;
        int max_votes = -1;
        
        for (const auto& vote : class_votes) {
            if (vote.second > max_votes) {
                max_votes = vote.second;
                predicted_class = vote.first;
            }
        }
        
        return predicted_class;
    }
    
}