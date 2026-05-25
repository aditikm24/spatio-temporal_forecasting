def create_smoke_test():
    with open('main_all_stations.py', 'r', encoding='utf-8') as f:
        content = f.read()

    # Change epochs
    content = content.replace('epochs = 10', 'epochs = 1')
    
    # Add a break statement after 3 batches
    loop_code = """
            if (i + 1) % 500 == 0:
                logging.info(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")
"""
    new_loop_code = """
            if (i + 1) % 2 == 0:
                logging.info(f"SMOKE TEST Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")
            if i > 3:
                logging.info("SMOKE TEST: Breaking loop early.")
                break
"""
    content = content.replace(loop_code, new_loop_code)

    # Use a small sample of files for the smoke test to save time
    content = content.replace("csv_files = glob.glob('*.csv')", "csv_files = glob.glob('*.csv')[:2]")

    with open('smoke_test.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("smoke_test.py generated locally.")

if __name__ == "__main__":
    create_smoke_test()
