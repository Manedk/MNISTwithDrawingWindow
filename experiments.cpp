#include "mnist/data_handler.hpp"
#include "mnist/classifier.hpp"
#include "mnist/constants.hpp"
#include <iostream>
#include <vector>
#include <memory>
#include <iomanip>

int main() {
    std::cout << "=== Experimentos KNN - MNIST ===" << std::endl;
    
    try {
        // Cargar datos
        mnist::DataHandler handler(
            mnist::DEFAULT_TRAIN_IMAGES_DIR,
            mnist::DEFAULT_TRAIN_LABELS_FILE,
            mnist::NUM_CLASSES
        );
        
        // Dividir datos: 50% train, 25% validation, 25% test
        handler.setSplitPercentages(0.5, 0.25, 0.25);
        handler.loadData();
        
        const auto& training_data = handler.getTrainingData();
        const auto& validation_data = handler.getValidationData();
        
        std::cout << "\n📊 Datos cargados:" << std::endl;
        handler.printSummary();
        
        // Experimento: Probar diferentes valores de K
        std::cout << "\n🔬 Probando diferentes valores de K..." << std::endl;
        std::cout << std::setw(5) << "K" << std::setw(12) << "Precisión %" << std::endl;
        std::cout << std::string(20, '-') << std::endl;
        
        std::vector<int> k_values = {1, 3, 5, 7, 9, 11, 15};
        
        for (int k : k_values) {
            mnist::KNNClassifier knn(k);
            knn.train(training_data);
            
            // Evaluar rápido (100 muestras)
            int correct = 0;
            int test_samples = std::min(100, static_cast<int>(validation_data.size()));
            
            for (int i = 0; i < test_samples; ++i) {
                int predicted = knn.predict(*validation_data[i]);
                if (predicted == validation_data[i]->getLabel()) {
                    correct++;
                }
            }
            
            double accuracy = static_cast<double>(correct) / test_samples;
            std::cout << std::setw(5) << k 
                      << std::setw(11) << std::fixed << std::setprecision(1) 
                      << (accuracy * 100) << "%" << std::endl;
        }
        
        std::cout << "\n✅ Experimentos completados!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}