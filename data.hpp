#ifndef MNIST_DATA_HPP
#define MNIST_DATA_HPP

#include <vector>
#include <string>

namespace mnist {
    
    class Data {
    private:
        std::vector<double> feature_vector;  // Valores de píxeles normalizados
        std::vector<double> class_vector;    // One-hot encoding de la clase
        int label;                           // Etiqueta original
        std::string file_name;               // Nombre del archivo de imagen
        
    public:
        // Constructores
        Data();
        Data(const std::vector<double>& features, int label);
        
        // Getters
        const std::vector<double>& getFeatureVector() const;
        const std::vector<double>& getClassVector() const;
        int getLabel() const;
        const std::string& getFileName() const;
        
        // Setters
        void setFeatureVector(const std::vector<double>& features);
        void setClassVector(const std::vector<double>& class_vec);
        void setLabel(int label);
        void setFileName(const std::string& filename);
        
        // Métodos útiles
        void appendToFeatureVector(double value);
        void setClassVector(int class_index, int num_classes);
        
        // Debug
        void printData() const;
    };
    
}

#endif // MNIST_DATA_HPP