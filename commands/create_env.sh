# Go to virtualenvs directory
cd ~/virtualenvs

# Create a new virtual environment
python3 -m venv $1

# Activate the virtual environment
source $1/bin/activate

# Install the required packages
pip install -r requirements.txt