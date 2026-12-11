use crate::matrix::Matrix;
use crate::matrix::Type;
use crate::matrix::Function;

pub struct LayerArch {
    pub r#type: Type,
    pub size: usize,
    pub activation: Function
}

pub fn build(arch_layers: &mut Vec<LayerArch>) -> Option<Vec<Matrix>> {
    let mut layers: Vec<Matrix> = Vec::new();

    if arch_layers[0].r#type != Type::INPUT || arch_layers[arch_layers.len() - 1].r#type != Type::OUTPUT {
	println!("ERROR (src/model.rs -> build()): Missing INPUT or OUTPUT layer.");
	return None;
    }

    if arch_layers[0].activation != Function::NONE {
	println!("WARNING (src/model.rs -> build()): Reseting INPUT layer's activation function to NONE.");
	arch_layers[0].activation = Function::NONE;
    }

    for layer in arch_layers {
	if layer.r#type != Type::INPUT {
	    layers.push(Matrix::new(Type::WEIGHT, Function::NONE, layers[layers.len() - 1].get_row(), layer.size));
	    layers.push(Matrix::new(Type::BIAS, Function::NONE, 1, layer.size));
	}
	layers.push(Matrix::new(layer.r#type.clone(), layer.activation.clone(), 1, layer.size));
    }

    Some(layers)
}

pub fn forward(model: &mut Vec<Matrix>, input_vector: Vec<f32>) {
    if input_vector.len() != model[0].get_row() {
	println!(
	    "ERROR (src/model.rs - forward()): Expected an input size of {}-element but found {}",
	    model[0].get_row(), 
	    input_vector.len()
	);
	return;
    }

    model[0].set_data(input_vector);
    
    let mut idx: usize = 3;
    while idx < model.len() {
	let (before, after) = model.split_at_mut(idx);

//	println!("DEBUGGING (src/model.rs - forward()): The self type of the object is {:?}", after[0].r#type);
	after[0].calculate_layer(
	    &before[idx - 3],
	    &before[idx - 2],
	    &before[idx - 1]
	);
	
	idx += 3;
    }
}

pub fn loss(model: &Vec<Matrix>, actual_output: &Vec<f32>) {
    let loss_value = model[model.len() - 1].compute_loss(&actual_output);
    println!("=> The loss is {:?}", loss_value);
}

pub fn backward(model: &mut Vec<Matrix>, actual_output: &Vec<f32>, learning_rate: &f32) {
    let model_size = model.len();

    // Compute Output Gradient
    let mut loss_gradient = Matrix::new(Type::HIDDEN_LAYER, Function::NONE, 1, 1);
    loss_gradient.set_data(model[model_size - 1].compute_loss_gradient(&actual_output));

    let mut weights = Matrix::new(Type::WEIGHT, Function::NONE, 1, 1);
    weights.set_data(vec![1.0]);

    model[model_size - 1].compute_layer_gradients(&mut weights, &loss_gradient);

    // Compute Gradients for the rest of the model
    let mut idx: usize = 3;
    while idx < model_size {
	let (before, after) = model.split_at_mut(model_size - 1 - idx);

	if let [forward_layer, weights, biases, gradient_layer, ..] = &mut after[..] {
//	    println!("======> OLD <======");
//	    gradient_layer.display(); println!();
//	    biases.display(); println!();
//	    weights.display(); println!();
//	    forward_layer.display();
//	    println!("===================\n");
	
	    // Optimize Biases
	    let biases_copy = biases.clone();
	    biases.compute_bias_gradients(&gradient_layer);
	    biases.optimize_weights(&biases_copy, &learning_rate);

	    // Optimize Weights
	    let mut weights_copy = weights.clone();
	    weights.compute_weight_gradients(&forward_layer, &gradient_layer);
	    weights.optimize_weights(&weights_copy, &learning_rate);

	    // Compute Layer Gradients
	    if(forward_layer.r#type != Type::INPUT) {
	    	forward_layer.compute_layer_gradients(&mut weights_copy, &gradient_layer);
	    }

//	    println!("======> NEW <======");
//	    gradient_layer.display(); println!();
//	    biases.display(); println!();
//	    weights.display(); println!();
//	    forward_layer.display();
//	    println!("===================\n\n");
	} else {
	    println!("ERROR (src/model.rs - backward()): 4-elements are expected to be destructed.");
	    return;
	}
    	
	idx += 3; 
   }
}
