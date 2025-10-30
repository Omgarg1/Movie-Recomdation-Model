# Create Streamlit configuration directory
mkdir -p ~/.streamlit/

# Create the config.toml file with proper settings
echo "\
[server]\n\
port = \$PORT\n\
enableCORS = false\n\
headless = true\n\
\n\
" > ~/.streamlit/config.toml
