from tfcrnn.runners import FMARunner
from tfcrnn.config import Config


def main():
  config = Config()
  config.parse_cli()
  config.print()
  
  runner = FMARunner(config)
  
  print(runner.model)
  print(f'\n=> Num params: {sum([p.numel() for p in runner.model.parameters()]):,}')
  
  epoch = 0
  for epoch in range(epoch + 1, config.num_max_epochs + 1):
    print(f'Epoch {epoch:2}')
    loss_train, scores_train = runner.train()
    loss_valid, scores_valid = runner.validate()
    print(f'Train loss: {loss_train}, Train Accuracy: {scores_train}')
    print(f'Eval loss: {loss_valid}, Train Accuracy: {scores_valid}')
  
  print('-' * 80)
  print(f'Training finished after {config.num_max_epochs} epochs.')
  print('-' * 80)
    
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
