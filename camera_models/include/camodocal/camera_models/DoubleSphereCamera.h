#ifndef DOUBLESPHERE_CAMERA_H
#define DOUBLESPHERE_CAMERA_H

#include <opencv2/core/core.hpp>
#include <string>

#include "Camera.h"

namespace camodocal
{

/**
 * Double Sphere Camera Model
 * V. Usenko, N. Demmel, D. Cremers,
 * "The Double Sphere Camera Model", 3DV 2018
 *
 * Parameters: alpha, xi, fx, fy, cx, cy
 */

class DoubleSphereCamera : public Camera
{
public:
    class Parameters : public Camera::Parameters
    {
    public:
        Parameters();
        Parameters(const std::string& cameraName,
                   int w, int h,
                   double alpha, double xi,
                   double fx, double fy,
                   double cx, double cy);

        double& alpha(void);
        double& xi(void);
        double& fx(void);
        double& fy(void);
        double& cx(void);
        double& cy(void);

        double alpha(void) const;
        double xi(void) const;
        double fx(void) const;
        double fy(void) const;
        double cx(void) const;
        double cy(void) const;

        bool readFromYamlFile(const std::string& filename);
        void writeToYamlFile(const std::string& filename) const;

        Parameters& operator=(const Parameters& other);
        friend std::ostream& operator<<(std::ostream& out, const Parameters& params);

    private:
        double m_alpha;
        double m_xi;
        double m_fx;
        double m_fy;
        double m_cx;
        double m_cy;
    };

    DoubleSphereCamera();
    DoubleSphereCamera(const Parameters& params);

    Camera::ModelType modelType(void) const;
    const std::string& cameraName(void) const;
    int imageWidth(void) const;
    int imageHeight(void) const;

    void estimateIntrinsics(const cv::Size& boardSize,
                            const std::vector<std::vector<cv::Point3f>>& objectPoints,
                            const std::vector<std::vector<cv::Point2f>>& imagePoints);

    // Lift points from the image plane to the sphere
    void liftSphere(const Eigen::Vector2d& p, Eigen::Vector3d& P) const;

    // Lift points from the image plane to the projective space
    void liftProjective(const Eigen::Vector2d& p, Eigen::Vector3d& P) const;

    // Projects 3D points to the image plane
    void spaceToPlane(const Eigen::Vector3d& P, Eigen::Vector2d& p) const;

    void undistToPlane(const Eigen::Vector2d& p_u, Eigen::Vector2d& p) const;

    cv::Mat initUndistortRectifyMap(cv::Mat& map1,
                                    cv::Mat& map2,
                                    float fx = -1.0f,
                                    float fy = -1.0f,
                                    cv::Size imageSize = cv::Size(0, 0),
                                    float cx = -1.0f,
                                    float cy = -1.0f,
                                    cv::Mat rmat = cv::Mat::eye(3, 3, CV_32F)) const;

    int parameterCount(void) const;

    const Parameters& getParameters(void) const;
    void setParameters(const Parameters& params);

    void readParameters(const std::vector<double>& parameters);
    void writeParameters(std::vector<double>& parameters) const;

    void writeParametersToYamlFile(const std::string& filename) const;

    std::string parametersToString(void) const;

private:
    Parameters mParameters;
};

typedef boost::shared_ptr<DoubleSphereCamera> DoubleSphereCameraPtr;
typedef boost::shared_ptr<const DoubleSphereCamera> DoubleSphereCameraConstPtr;

}

#endif
