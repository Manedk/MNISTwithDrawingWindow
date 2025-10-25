#include "mnist/data_handler.hpp"
#include "mnist/classifier.hpp"
#include "mnist/constants.hpp"
#include <iostream>
#include <vector>
#include <memory>
#include <iomanip>

// Función para probar diferentes valores de K
void runKExperiments(const std::vector<std::unique_ptr<mnist::Data>>& train_data,
                    const std::vector<std::unique_ptr<mnist::Data>>& validation_data) {
    std::cout << "\n=== Experimentos con diferentes valores de K ===" << std::endl;
    std::cout << std::setw(5) << "K" << std::setw(12) << "Precisión %" << std::setw(15) << "Muestras" << std::endl;
    std::cout << std::string(35, '-') << std::endl;
    
    // Valores de K a probar
    std::vector<int> k_values = {1, 3, 5, 7, 9, 11, 15};
    
    int best_k = 1;
    double best_accuracy = 0.0;
    
    for (int k : k_values) {
        std::cout << "Probando K=" << k << "... ";
        std::cout.flush();
        
        mnist::KNNClassifier knn(k);
        knn.train(train_data);
        
        // Evaluar con una muestra para ahorrar tiempo (200 muestras)
        int correct = 0;
        int sample_size = std::min(200, static_cast<int>(validation_data.size()));
        int step = std::max(1, static_cast<int>(validation_data.size()) / sample_size);
        
        for (int i = 0; i < static_cast<int>(validation_data.size()) && 
             (i / step) < sample_size; i += step) {
            int predicted = knn.predict(*validation_data[i]);
            if (predicted == validation_data[i]->getLabel()) {
                correct++;
            }
        }
        
        double accuracy = static_cast<double>(correct) / std::min(sample_size, static_cast<int>(validation_data.size()/step));
        std::cout << std::setw(10) << std::fixed << std::setprecision(2) 
                  << (accuracy * 100) << "%" << std::setw(12) << correct << "/" << std::min(sample_size, static_cast<int>(validation_data.size()/step)) << std::endl;
        
        if (accuracy > best_accuracy) {
            best_accuracy = accuracy;
            best_k = k;
        }
    }
    
    std::cout << "\n🏆 Mejor K: " << best_k 
              << " con precisión: " << std::fixed << std::setprecision(2) 
              << (best_accuracy * 100) << "%" << std::endl;
}

// Función para evaluar el modelo final
void evaluateFinalModel(const std::vector<std::unique_ptr<mnist::Data>>& train_data,
                       const std::vector<std::unique_ptr<mnist::Data>>& test_data,
                       int best_k) {
    std::cout << "\n=== Evaluación Final del Modelo (K=" << best_k << ") ===" << std::endl;
    
    mnist::KNNClassifier knn(best_k);
    knn.train(train_data);
    
    // Evaluar en datos de prueba
    int correct = 0;
    int total_tested = 0;
    int max_test_samples = std::min(1000, static_cast<int>(test_data.size()));
    int step = std::max(1, static_cast<int>(test_data.size()) / max_test_samples);
    
    std::cout << "Evaluando " << std::min(max_test_samples, static_cast<int>(test_data.size()/step)) << " muestras..." << std::endl;
    
    for (size_t i = 0; i < test_data.size() && 
         total_tested < max_test_samples; i += step) {
        int predicted = knn.predict(*test_data[i]);
        int actual = test_data[i]->getLabel();
        
        if (predicted == actual) {
            correct++;
        }
        total_tested++;
        
        if (total_tested % 100 == 0) {
            std::cout << "Procesadas " << total_tested << " muestras..." << std::endl;
        }
    }
    
    double final_accuracy = static_cast<double>(correct) / total_tested;
    std::cout << "\n🎯 Precisión Final: " << std::fixed << std::setprecision(2) 
              << (final_accuracy * 100) << "% (" << correct << "/" << total_tested << " correctas)" << std::endl;
}

int main() {
    std::cout << "=== MNIST Machine Learning Project ===" << std::endl;
    std::cout << "Iniciando carga de datos..." << std::endl;
    
    try {
        // Crear manejador de datos
        mnist::DataHandler train_handler(
            mnist::DEFAULT_TRAIN_IMAGES_DIR,
            mnist::DEFAULT_TRAIN_LABELS_FILE,
            mnist::NUM_CLASSES
        );
        
        // Configurar división de datos (60% train, 20% validation, 20% test)
        train_handler.setSplitPercentages(0.6, 0.2, 0.2);
        
        // Cargar los datos
        train_handler.loadData();
        train_handler.printSummary();
        
        // Obtener datos
        const auto& training_data = train_handler.getTrainingData();
        const auto& validation_data = train_handler.getValidationData();
        const auto& test_data = train_handler.getTestData();
        
        if (training_data.empty() || validation_data.empty() || test_data.empty()) {
            std::cerr << "Error: No hay suficientes datos para realizar experimentos" << std::endl;
            return 1;
        }
        
        // Mostrar muestra de datos
        if (!training_data.empty()) {
            std::cout << "\n📊 Muestra de datos de entrenamiento:" << std::endl;
            mnist::DataHandler::printDataSample(*training_data[0]);
        }
        
        // === EXPERIMENTO 1: Encontrar el mejor valor de K ===
        std::cout << "\n🚀 Iniciando experimentos..." << std::endl;
        runKExperiments(training_data, validation_data);
        
        // === EXPERIMENTO 2: Evaluar el mejor modelo ===
        // Aquí puedes usar K=3 por defecto o el mejor K encontrado
        evaluateFinalModel(training_data, test_data, 3);
        
        std::cout << "\n✅ ¡Experimentos completados exitosamente!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}