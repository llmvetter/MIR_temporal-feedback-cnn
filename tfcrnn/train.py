from tfcrnn.runners import FMARunner
from tfcrnn.config import Config


def main():
  config = Config()
  config.parse_cli()
  config.print()
  
  runner = FMARunner(config)
  
  print(runner.model)
  print(f'\n=> Num params: {sum([p.numel() for p in runner.model.parameters()]):,}')
  # Adding history for plotting
  history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
  
  epoch = 0
  for epoch in range(epoch + 1, config.num_max_epochs + 1):
    print(f'Epoch {epoch:2}')
    loss_train, scores_train = runner.train()
    loss_valid, scores_valid = runner.validate()

    history["train_loss"].append(loss_train)
    history["val_loss"].append(loss_valid)
    history["train_acc"].append(scores_train["score"])
    history["val_acc"].append(scores_valid["score"])
    
    print(f'Train loss: {loss_train}, Train Accuracy: {scores_train}')
    print(f'Eval loss: {loss_valid}, Train Accuracy: {scores_valid}')
  
  print('-' * 80)
  print(f'Training finished after {config.num_max_epochs} epochs.')
  print('-' * 80)

  plt.figure(figsize=(10, 4))

  # 1. Loss plot
  plt.subplot(1, 2, 1)
  plt.plot(history["train_loss"], label="Train Loss", marker="o")
  plt.plot(history["val_loss"], label="Validation Loss", marker="o")
  plt.title("Training & Validation Loss")
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.legend()
  plt.grid(True, linestyle="--", alpha=0.6)

  # 2. Accuracy plot
  plt.subplot(1, 2, 2)
  plt.plot(history["train_acc"], label="Train Accuracy", marker="o")
  plt.plot(history["val_acc"], label="Validation Accuracy", marker="o")
  plt.title("Training & Validation Accuracy")
  plt.xlabel("Epoch")
  plt.ylabel("Accuracy")
  plt.legend()
  plt.grid(True, linestyle="--", alpha=0.6)

  plt.tight_layout()
  plt.savefig("training_curves.png", dpi=150)
  plt.show()

  print('Running final evaluation on the Test set...')
  loss_test, scores_test = runner.eval(runner.loader_test)
  
  final_scores = {
      'final_loss_test': loss_test,
      **{f'final_{k}_test': v for k, v in scores_test.items()}
  }
  print('\n=> Final Test Results:')
  for k, v in final_scores.items():
      print(f'=> {k:12}: {v:.4f}')
  print('=> Done.')


if __name__ == '__main__':
  main()
