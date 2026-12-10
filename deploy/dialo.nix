# The Deployment, Service and disruption budget for the cluster in dialohq/dialo, written as
# the entries of `resources` its k8s/apps modules hold. `image` is the tag the image workflow
# pushed and `bundle` the model folder on the shared volume, so a rollout names both.
{
  containerSecurityContext,
  image,
  bundle,
}: let
  name = "tinfer-tts";
  labels."app.kubernetes.io/name" = name;
  grpcProbe = {
    grpc.port = 50051;
    periodSeconds = 5;
    timeoutSeconds = 3;
  };
in {
  services.${name}.spec = {
    # Headless: a gRPC client keeps one connection, so it has to see every pod to spread
    # its streams over them.
    clusterIP = "None";
    selector = labels;
    ports = [
      {
        name = "grpc";
        protocol = "TCP";
        port = 50051;
        targetPort = 50051;
      }
    ];
  };

  podDisruptionBudgets.${name}.spec = {
    minAvailable = 1;
    selector.matchLabels = labels;
  };

  deployments.${name}.spec = {
    replicas = 2;
    minReadySeconds = 10;
    revisionHistoryLimit = 2;
    # A pod of the next version serves before one of this version drains.
    strategy.rollingUpdate = {
      maxSurge = 1;
      maxUnavailable = 0;
    };
    selector.matchLabels = labels;
    template.metadata.labels = labels;
    template.metadata.annotations."nvidia.com/use-gputype" = "5090";
    template.spec = {
      runtimeClassName = "nvidia";
      # Longer than the server's drain of 30 s, so open streams finish before a kill.
      terminationGracePeriodSeconds = 45;
      topologySpreadConstraints = [
        {
          maxSkew = 1;
          topologyKey = "kubernetes.io/hostname";
          whenUnsatisfiable = "ScheduleAnyway";
          labelSelector.matchLabels = labels;
        }
      ];
      containers = [
        {
          inherit name image;
          imagePullPolicy = "IfNotPresent";
          resources.limits = {
            "nvidia.com/gpu" = "1";
            # 4.6 GB of weights, 6 GB of key-value cache and the codec.
            "nvidia.com/gpumem" = "16000";
          };
          ports = [
            {
              name = "grpc";
              containerPort = 50051;
            }
            {
              name = "http";
              containerPort = 8000;
            }
            {
              name = "metrics";
              containerPort = 9184;
            }
          ];
          # The gRPC health service reports not serving while the model cannot render.
          startupProbe = grpcProbe // {failureThreshold = 60;};
          readinessProbe = grpcProbe // {failureThreshold = 2;};
          livenessProbe = {
            httpGet = {
              path = "/livez";
              port = 8000;
            };
            periodSeconds = 10;
            timeoutSeconds = 3;
            failureThreshold = 3;
          };
          volumeMounts = [
            {
              mountPath = "/models/codeclm";
              name = "data";
              subPath = bundle;
              readOnly = true;
            }
          ];
          securityContext = containerSecurityContext;
        }
      ];
      imagePullSecrets = [{name = "docker-auth";}];
      volumes = [
        {
          name = "data";
          persistentVolumeClaim.claimName = "dialo-ai-data-wax";
        }
      ];
    };
  };
}
