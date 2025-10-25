# Makefile para MNIST ML Project

# Variables
CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O2
INCLUDES = -Iinclude
TARGET = mnist_ml
BUILD_DIR = build
SRC_DIR = src
INCLUDE_DIR = include

# Configuración de OpenCV para macOS
OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null || echo "-I/usr/local/opt/opencv/include/opencv4")
OPENCV_LIBS := $(shell pkg-config --libs opencv4 2>/dev/null || echo "-L/usr/local/opt/opencv/lib -lopencv_core -lopencv_imgcodecs -lopencv_imgproc -lopencv_highgui -lopencv_videoio -lopencv_imgcodecs")

# Usar OpenCV
CXXFLAGS += -DUSE_OPENCV
INCLUDES += $(OPENCV_CFLAGS)
LIBS = $(OPENCV_LIBS)

# Archivos fuente
SOURCES = $(SRC_DIR)/main.cpp \
          $(SRC_DIR)/data.cpp \
          $(SRC_DIR)/data_handler.cpp \
          $(SRC_DIR)/classifier.cpp

# Archivos objeto
OBJECTS = $(SOURCES:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)

# Directorios
DIRECTORIES = $(BUILD_DIR) $(BUILD_DIR)/mnist

# Regla por defecto
.PHONY: all
all: $(DIRECTORIES) $(TARGET)

# Crear directorios necesarios
$(DIRECTORIES):
	mkdir -p $@

# Regla para construir el ejecutable principal
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LIBS)

# Regla para compilar archivos .cpp a .o
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Limpiar archivos compilados
.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)/*.o $(BUILD_DIR)/mnist/*.o $(TARGET) mnist_experiments mnist_gui
	echo "Archivos compilados eliminados"

# Limpiar todo
.PHONY: clean-all
clean-all: clean
	rm -rf $(BUILD_DIR)
	echo "Directorio build eliminado"

# Ejecutar el programa principal
.PHONY: run
run: $(TARGET)
	./$(TARGET)

# Ejecutar experimentos
.PHONY: experiments
experiments: $(DIRECTORIES) mnist_experiments

mnist_experiments: $(BUILD_DIR)/experiments.o $(BUILD_DIR)/data.o $(BUILD_DIR)/data_handler.o $(BUILD_DIR)/classifier.o
	$(CXX) $(CXXFLAGS) -o mnist_experiments $^ $(LIBS)

$(BUILD_DIR)/experiments.o: $(SRC_DIR)/experiments.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Interfaz gráfica
.PHONY: gui
gui: $(DIRECTORIES) mnist_gui

mnist_gui: $(BUILD_DIR)/inference_gui.o $(BUILD_DIR)/data.o $(BUILD_DIR)/data_handler.o $(BUILD_DIR)/classifier.o
	$(CXX) $(CXXFLAGS) -o mnist_gui $^ $(LIBS)

$(BUILD_DIR)/inference_gui.o: $(SRC_DIR)/inference_gui.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Verificar estructura del dataset
.PHONY: check-dataset
check-dataset:
	./check_dataset_structure.sh

# Compilar y ejecutar
.PHONY: build-run
build-run: all run

# Compilar y ejecutar experimentos
.PHONY: run-experiments
run-experiments: experiments
	./mnist_experiments

# Compilar y ejecutar GUI
.PHONY: run-gui
run-gui: gui
	./mnist_gui

# Ayuda
.PHONY: help
help:
	@echo "Comandos disponibles:"
	@echo "  make          - Compilar el proyecto principal"
	@echo "  make run      - Ejecutar el programa principal"
	@echo "  make experiments - Compilar los experimentos"
	@echo "  make run-experiments - Compilar y ejecutar experimentos"
	@echo "  make gui      - Compilar la interfaz gráfica"
	@echo "  make run-gui  - Compilar y ejecutar la interfaz gráfica"
	@echo "  make clean    - Limpiar archivos compilados"
	@echo "  make clean-all - Limpiar todo incluyendo build/"
	@echo "  make check-dataset - Verificar estructura del dataset"
	@echo "  make build-run - Compilar y ejecutar programa principal"
	@echo "  make help     - Mostrar esta ayuda"

# Dependencias de cabeceras
$(BUILD_DIR)/data.o: $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/constants.hpp
$(BUILD_DIR)/data_handler.o: $(INCLUDE_DIR)/mnist/data_handler.hpp $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/constants.hpp
$(BUILD_DIR)/classifier.o: $(INCLUDE_DIR)/mnist/classifier.hpp $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/constants.hpp
$(BUILD_DIR)/main.o: $(INCLUDE_DIR)/mnist/data_handler.hpp $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/classifier.hpp $(INCLUDE_DIR)/mnist/constants.hpp
$(BUILD_DIR)/experiments.o: $(INCLUDE_DIR)/mnist/data_handler.hpp $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/classifier.hpp $(INCLUDE_DIR)/mnist/constants.hpp
$(BUILD_DIR)/inference_gui.o: $(INCLUDE_DIR)/mnist/data_handler.hpp $(INCLUDE_DIR)/mnist/data.hpp $(INCLUDE_DIR)/mnist/classifier.hpp $(INCLUDE_DIR)/mnist/constants.hpp