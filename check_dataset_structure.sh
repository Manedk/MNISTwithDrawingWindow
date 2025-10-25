cat > check_dataset_structure.sh << 'EOF'
#!/bin/bash

echo "🔍 Verificando estructura del dataset..."

# Verificar directorios
directories=("data/train" "data/test")
files=("data/train_labels.csv" "data/test_labels.csv")

all_good=true

for dir in "${directories[@]}"; do
    if [ -d "$dir" ]; then
        file_count=$(find "$dir" -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" | wc -l)
        echo "✅ $dir existe - $file_count imágenes"
    else
        echo "❌ $dir NO existe"
        all_good=false
    fi
done

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        line_count=$(wc -l < "$file" 2>/dev/null || echo "0")
        echo "✅ $file existe - $line_count líneas"
    else
        echo "❌ $file NO existe"
        all_good=false
    fi
done

if $all_good; then
    echo "🎉 Estructura del dataset verificada correctamente!"
    
    # Mostrar ejemplos de archivos
    echo ""
    echo "📝 Ejemplo de train_labels.csv (primeras 5 líneas):"
    head -5 data/train_labels.csv
    
    echo ""
    echo "🖼️  Ejemplo de imágenes en train/ (primeras 5):"
    find data/train -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" | head -5
else
    echo "💡 Crea la estructura necesaria:"
    echo "   data/train/ - imágenes de entrenamiento"
    echo "   data/test/ - imágenes de prueba" 
    echo "   data/train_labels.csv - etiquetas de entrenamiento"
    echo "   data/test_labels.csv - etiquetas de prueba"
fi
EOF

chmod +x check_dataset_structure.sh