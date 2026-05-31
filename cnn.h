#ifndef CNN_H
#define CNN_H

#include <vector>
#include <algorithm>
#include <random>

enum ActivationFunction {SIGMOID, RELU, LEAKYRELU};
enum ConnectionMethod {FULL};

double Sigmoid(double x0);
double DiffSigmoid(double x0);
double ReLU(double x0);
double DiffReLU(double x0);
double LeakyReLU(double x0);
double DiffLeakyReLU(double x0);

class Neuron
{
public:
	double x;
	double b;
	double v;
	double delta;
	int n_in;
	int n_out;
	double rate;
	std::vector<Neuron*> in;
	std::vector<Neuron*> out;
	std::vector<double> w_in;
	std::vector<double*> w_out;
	double (*f)(double x0);
	double (*df)(double x0);
	Neuron(double biase, double learn_rate, ActivationFunction AF);
	void forward();
	void backward();
	void backward(double expect);
	void update();
};

class Layer
{
public:
	int n_neuron;
	std::vector<Neuron> neurons;
	std::vector<Layer*> in;
	std::vector<Layer*> out;
	void copy_x(std::vector<double> xarray);
	void forward();
	void backward();
	void calc_delta(std::vector<double> output);
	void update();
};

class NeutralNetwork
{
private:
	std::vector<std::pair<std::vector<double>, std::vector<double>>> train_data;
	double x_min, x_max, y_min, y_max;
	std::mt19937 rng;
	void load_data();

public:
	int n_layer;
	std::vector<Layer> layers;
	int epoch;
	double err_limit;
	NeutralNetwork();
	void connect(int left, int right, ConnectionMethod method);
	void forward(std::vector<double> x);
	void backward(std::vector<double> y);
	double get_error(std::vector<double> expect);
	void show_network();
	void train();
	void validate();
	void validate_original_x();
};

#endif
