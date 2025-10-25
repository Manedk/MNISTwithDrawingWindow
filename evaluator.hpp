#ifndef MNIST_EVALUATOR_HPP
#define MNIST_EVALUATOR_HPP

#include "data.hpp"
#include <vector>
#include <memory>
#include <map>

namespace mnist {
    
    class Evaluator {
    public:
        struct Metrics {
            double accuracy;
            double precision;
            double recall;
            double f1_score;
        };
        
        static void printConfusionMatrix(const std::vector<int>& predictions, 
                                       const std::vector<int>& actual_labels,
                                       int num_classes = 10);
        
        static Metrics calculateMetrics(const std::vector<int>& predictions,
                                      const std::vector<int>& actual_labels,
                                      int class_index);
        
        static void printDetailedReport(const std::vector<int>& predictions,
                                      const std::vector<int>& actual_labels,
                                      int num_classes = 10);
    };
    
}

#endif // MNIST_EVALUATOR_HPP
