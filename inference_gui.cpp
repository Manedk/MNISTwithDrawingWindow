#include "mnist/classifier.hpp"
#include "mnist/data_handler.hpp"
#include "mnist/constants.hpp"
#include "mnist/data.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <vector>
#include <memory>
#include <string>

// Variable global para el estado de dibujo
static bool g_drawing = false;

// Función de callback para el mouse (compatible con OpenCV)
void onMouse(int event, int x, int y, int, void* userdata) {
    cv::Mat* canvas = static_cast<cv::Mat*>(userdata);

    if (event == cv::EVENT_LBUTTONDOWN) {
        g_drawing = true;
        cv::circle(*canvas, cv::Point(x, y), 8, cv::Scalar(0), -1);
    }
    else if (event == cv::EVENT_MOUSEMOVE && g_drawing) {
        cv::line(*canvas, cv::Point(x, y), cv::Point(x, y), cv::Scalar(0), 16);
    }
    else if (event == cv::EVENT_LBUTTONUP) {
        g_drawing = false;
    }
}

class MNISTPredictor {
private:
    mnist::KNNClassifier classifier;
    bool is_trained;
    
public:
    MNISTPredictor() : classifier(3), is_trained(false) {}
    
    bool trainModel() {
        std::cout << "Entrenando modelo MNIST..." << std::endl;
        
        try {
            mnist::DataHandler handler(
                mnist::DEFAULT_TRAIN_IMAGES_DIR,
                mnist::DEFAULT_TRAIN_LABELS_FILE,
                mnist::NUM_CLASSES
            );
            
            // Usar una porción más pequeña para entrenamiento rápido
            handler.setSplitPercentages(0.3, 0.35, 0.35); // Solo 30% para entrenamiento
            handler.loadData();
            
            const auto& training_data = handler.getTrainingData();
            if (training_data.empty()) {
                std::cerr << "Error: No hay datos de entrenamiento" << std::endl;
                return false;
            }
            
            classifier.train(training_data);
            is_trained = true;
            std::cout << "✅ Modelo entrenado exitosamente!" << std::endl;
            return true;
            
        } catch (const std::exception& e) {
            std::cerr << "Error durante el entrenamiento: " << e.what() << std::endl;
            return false;
        }
    }
    
    int predictImage(const cv::Mat& image) {
        if (!is_trained) {
            std::cerr << "Error: El modelo no ha sido entrenado" << std::endl;
            return -1;
        }
        
        // Preprocesar la imagen
        cv::Mat processed = preprocessImage(image);
        
        // Convertir a vector de características
        std::vector<double> features = imageToFeatures(processed);
        
        // Crear objeto Data para predicción
        mnist::Data test_data(features, 0); // La etiqueta no importa para predicción
        
        // Realizar predicción
        return classifier.predict(test_data);
    }
    
private:
    cv::Mat preprocessImage(const cv::Mat& image) {
        cv::Mat gray, resized, normalized;
        
        // Convertir a escala de grises si es necesario
        if (image.channels() == 3) {
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = image.clone();
        }
        
        // Invertir colores si es necesario (MNIST tiene fondo negro)
        cv::bitwise_not(gray, gray);
        
        // Redimensionar a 28x28
        cv::resize(gray, resized, cv::Size(28, 28), 0, 0, cv::INTER_AREA);
        
        // Normalizar a valores entre 0 y 1
        resized.convertTo(normalized, CV_64F, 1.0/255.0);
        
        return normalized;
    }
    
    std::vector<double> imageToFeatures(const cv::Mat& image) {
        std::vector<double> features;
        features.reserve(mnist::IMAGE_SIZE);
        
        for (int i = 0; i < image.rows; ++i) {
            for (int j = 0; j < image.cols; ++j) {
                features.push_back(image.at<double>(i, j));
            }
        }
        
        return features;
    }
};

void showInstructions() {
    std::cout << "\n=== Clasificador MNIST Interactivo ===" << std::endl;
    std::cout << "Comandos disponibles:" << std::endl;
    std::cout << "  'cargar' - Cargar una imagen para predecir" << std::endl;
    std::cout << "  'dibujar' - Dibujar un dígito en la ventana" << std::endl;
    std::cout << "  'salir' - Salir del programa" << std::endl;
    std::cout << "=====================================" << std::endl;
}


void drawDigitInterface(MNISTPredictor& predictor) {
    cv::Mat canvas = cv::Mat::ones(200, 200, CV_8UC1) * 255;
    cv::Mat display_canvas;
    cv::cvtColor(canvas, display_canvas, cv::COLOR_GRAY2BGR);
    
    cv::namedWindow("Dibuja un dígito - Presiona 'c' para predecir, 'r' para reiniciar, 'ESC' para salir");
    cv::setMouseCallback("Dibuja un dígito - Presiona 'c' para predecir, 'r' para reiniciar, 'ESC' para salir", onMouse, &canvas);
    
    while (true) {
        cv::cvtColor(canvas, display_canvas, cv::COLOR_GRAY2BGR);
        cv::putText(display_canvas, "Dibuja un digito (0-9)", cv::Point(10, 30), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        cv::putText(display_canvas, "c: predecir, r: reiniciar, ESC: salir", cv::Point(10, 180), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        
        cv::imshow("Dibuja un dígito - Presiona 'c' para predecir, 'r' para reiniciar, 'ESC' para salir", display_canvas);
        
        int key = cv::waitKey(1) & 0xFF;
        
        if (key == 27) { // ESC
            break;
        }
        else if (key == 'c' || key == 'C') { // Predecir
            if (cv::countNonZero(canvas == 0) > 50) { // Si hay suficiente dibujo
                // Preprocesar para MNIST
                cv::Mat prediction_image;
                cv::resize(canvas, prediction_image, cv::Size(28, 28), 0, 0, cv::INTER_AREA);
                
                int prediction = predictor.predictImage(prediction_image);
                if (prediction >= 0) {
                    std::cout << "🎯 Predicción: " << prediction << std::endl;
                    cv::putText(display_canvas, "Prediccion: " + std::to_string(prediction), 
                               cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
                    cv::imshow("Dibuja un dígito - Presiona 'c' para predecir, 'r' para reiniciar, 'ESC' para salir", display_canvas);
                    cv::waitKey(2000); // Mostrar resultado por 2 segundos
                }
            } else {
                std::cout << "Por favor dibuja un dígito primero" << std::endl;
            }
        }
        else if (key == 'r' || key == 'R') { // Reiniciar
            canvas = cv::Mat::ones(200, 200, CV_8UC1) * 255;
            g_drawing = false;
        }
    }
    
    cv::destroyAllWindows();
}


void loadImageInterface(MNISTPredictor& predictor) {
    std::cout << "Ingrese la ruta de la imagen: ";
    std::string image_path;
    std::getline(std::cin, image_path);
    
    if (image_path.empty()) {
        std::cout << "Ruta vacía" << std::endl;
        return;
    }
    
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        std::cout << "No se pudo cargar la imagen: " << image_path << std::endl;
        return;
    }
    
    int prediction = predictor.predictImage(image);
    if (prediction >= 0) {
        std::cout << "🎯 Predicción para " << image_path << ": " << prediction << std::endl;
        
        // Mostrar la imagen y la predicción
        cv::Mat display_image;
        if (image.channels() == 1) {
            cv::cvtColor(image, display_image, cv::COLOR_GRAY2BGR);
        } else {
            display_image = image.clone();
        }
        
        cv::putText(display_image, "Prediccion: " + std::to_string(prediction), 
                   cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
        
        cv::imshow("Imagen y Prediccion", display_image);
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
}

int main() {
    std::cout << "=== MNIST Classifier GUI ===" << std::endl;
    
    // Crear predictor y entrenar modelo
    MNISTPredictor predictor;
    if (!predictor.trainModel()) {
        std::cerr << "Error al entrenar el modelo" << std::endl;
        return 1;
    }
    
    showInstructions();
    
    std::string command;
    while (true) {
        std::cout << "\nIngrese comando: ";
        std::getline(std::cin, command);
        
        if (command == "salir" || command == "exit") {
            break;
        }
        else if (command == "cargar" || command == "load") {
            loadImageInterface(predictor);
        }
        else if (command == "dibujar" || command == "draw") {
            drawDigitInterface(predictor);
        }
        else if (command == "ayuda" || command == "help") {
            showInstructions();
        }
        else {
            std::cout << "Comando no reconocido. Use 'ayuda' para ver los comandos disponibles." << std::endl;
        }
    }
    
    std::cout << "¡Hasta luego!" << std::endl;
    return 0;
}
