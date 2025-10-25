#ifndef MNIST_CLASSIFIER_HPP
#define MNIST_CLASSIFIER_HPP

#include "data.hpp"
#include <vector>
#include <memory>

namespace mnist {
    
    class Classifier {
    protected:
        std::vector<std::unique_ptr<Data>>* training_data;
        int num_classes;
        
    public:
        Classifier();
        virtual ~Classifier() = default;
        
        virtual void train(const std::vector<std::unique_ptr<Data>>& train_data);
        virtual int predict(const Data& test_data) = 0;
        virtual double evaluate(const std::vector<std::unique_ptr<Data>>& test_data);
    };
    
    class KNNClassifier : public Classifier {
    private:
        int k;
        double calculateDistance(const std::vector<double>& a, const std::vector<double>& b);
        
    public:
        KNNClassifier(int k_value = 4);
        virtual ~KNNClassifier() = default;
        
        int predict(const Data& test_data) override;
        void setK(int k_value);
    };
    
}

#endif // MNIST_CLASSIFIER_HPP
