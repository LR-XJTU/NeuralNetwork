#include <iostream>
#include "cnn.h"
using namespace std;
int main()
{
	NeutralNetwork CNN;
	CNN.train();
	CNN.validate_original_x();
	//while(1) CNN.validate();
	return 0;
}
