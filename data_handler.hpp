#ifndef MNIST_DATA_HANDLER_HPP
#define MNIST_DATA_HANDLER_HPP

#include "data.hpp"
#include <vector>
#include <string>
#include <memory>

namespace mnist {
    
    class DataHandler {
    private:
        std::vector<std::unique_ptr<Data>> data_array;      // Todos los datos
        std::vector<std::unique_ptr<Data>> training_data;   // Datos de entrenamiento
        std::vector<std::unique_ptr<Data>> test_data;       // Datos de prueba
        std::vector<std::unique_ptr<Data>> validation_data; // Datos de validación
        
        std::string images_dir;     // Directorio de imágenes
        std::string labels_file;    // Archivo de etiquetas
        int num_classes;            // Número de clases
        double train_percent;       // Porcentaje de entrenamiento
        double test_percent;        // Porcentaje de prueba
        double validation_percent;  // Porcentaje de validación
        
        // Métodos privados
        void loadImagesAndLabels();
        void splitData();
        void normalizeData();
        std::vector<double> readImageFile(const std::string& filepath);
        int readLabelFromFile(const std::string& filename);
        
    public:
        // Constructor
        DataHandler(const std::string& images_directory, 
                   const std::string& labels_filename,
                   int num_classes = 10);
        
        // Destructor
        ~DataHandler();
        
        // Métodos principales
        void loadData();
        void printSummary() const;
        
        // Getters
        const std::vector<std::unique_ptr<Data>>& getTrainingData() const;
        const std::vector<std::unique_ptr<Data>>& getTestData() const;
        const std::vector<std::unique_ptr<Data>>& getValidationData() const;
        const std::vector<std::unique_ptr<Data>>& getDataArray() const;
        
        // Configuración
        void setSplitPercentages(double train_pct, double test_pct, double val_pct = 0.0);
        
        // Utilidades
        static void printDataSample(const Data& data);
        int getTotalSamples() const;
    };
    
}

#endif // MNIST_DATA_HANDLER_HPP